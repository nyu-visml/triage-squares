"""Phase 3: assign a likely cause to every misclassified CIFAR-10 test image.

An independent judge (CLIP, never trained on these labels' errors) gives, for each error with
label y and prediction p, a support for the label a_y and a support for the prediction a_p.
One rule for every judge (tau fixed before evaluation, default 0.6):
  if a_p >= tau    -> label      (suspected label error: the judge sides with the prediction)
  elif a_y >= tau  -> model      (model weakness, residual: the judge sides with the label)
  else             -> ambiguous  (the judge is unsure, or favours a third class)
a_p is also the suspicion score: errors are reviewed by a_p, highest first (ties by score s).
The classifier score s is NOT used for assignment, only for ordering inside the view.

Two judges (--estimator):
  zeroshot (default, v2) a = CLIP zero-shot probabilities, softmax(scale * img @ text.T), from the
                         class names and the 18 CIFAR-10 prompt templates of the CLIP paper.
                         Uses no labels at all, so it cannot inherit label noise.
  knn      (v1)          a = vote fractions of the k nearest OTHER test images in CLIP space.
v2 replaced v1 after v1's "label errors" were checked against CIFAR-10H; the choice was made on a
dev half of the test set and confirmed once on the holdout half (03b_compare_estimators.py).

Inputs (./data): test_labels, test_probs, clip_test (Phase 2); clip_text, clip_logit_scale (Phase 2b)
Output:
  web/data/cifar10.json -- one item per test image: i, y, p, s, probs (10 classifier scores);
                           zeroshot: every item also has zs (10 CLIP zero-shot scores);
                           errors also get cause, a_y, a_p (and nbrs with --estimator knn)
  data/clip_knn50.npy   -- (10000, 50) CLIP neighbours of every test image, nearest first (knn only)

Usage:
  python notebooks/03_triage.py                              # v2, tau = 0.6
  python notebooks/03_triage.py --estimator knn --k 10       # v1 baseline: prints checks, exports nothing
  python notebooks/03_triage.py --tau 0.7 --no-export
  python notebooks/03_triage.py --probs test_probs_resnet56.npy --out cifar10_resnet56.json --name ResNet56
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
WEB = ROOT / "web" / "data"
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
CAUSES = ("label", "ambiguous", "model")


# ------------------------------------------------------------------ core
def l2norm(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)


def knn(emb, k, batch=1000):
    """Cosine kNN of every image among the OTHER images of the same set (self excluded).
    The neighbour indices do not depend on the labels, so compute them once and reuse
    them with clean or flipped labels."""
    emb = l2norm(emb)
    idx = np.empty((len(emb), k), dtype=np.int64)
    for s in range(0, len(emb), batch):
        S = emb[s:s + batch] @ emb.T
        rows = np.arange(len(S))
        S[rows, s + rows] = -np.inf                          # exclude the image itself
        part = np.argpartition(-S, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(S, part, 1), axis=1)
        idx[s:s + batch] = np.take_along_axis(part, order, 1)
    return idx


def rule(a_y, a_p, tau=0.6):
    """The decision rule shared by all judges. a_y / a_p: the judge's support for label / prediction.
    For tau > 0.5 at most one class can reach the threshold, so the order of checks does not matter.
    For tau <= 0.5 a tie between label and prediction counts as ambiguous."""
    cause = np.full(len(a_y), "ambiguous", dtype=object)
    cause[(a_y >= tau) & (a_y > a_p)] = "model"
    cause[(a_p >= tau) & (a_p > a_y)] = "label"
    return cause


def assign(y, p, nbr_labels, tau=0.6):
    """v1: supports are neighbour vote fractions. Returns (cause, a_y, a_p)."""
    a_y = (nbr_labels == y[:, None]).mean(1)
    a_p = (nbr_labels == p[:, None]).mean(1)
    return rule(a_y, a_p, tau), a_y, a_p


def zero_shot_probs(emb, text, scale):
    """CLIP zero-shot class probabilities of images (emb) given class embeddings (text)."""
    z = scale * l2norm(emb) @ l2norm(text).T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def triage_zeroshot(labels, preds, zs, tau=0.6):
    """v2: supports are CLIP zero-shot probabilities. They do not depend on any label, so with
    flipped labels (evaluation) only y changes. Returns (err indices, cause, a_y, a_p)."""
    err = np.flatnonzero(preds != labels)
    a_y, a_p = zs[err, labels[err]], zs[err, preds[err]]
    return err, rule(a_y, a_p, tau), a_y, a_p


def triage(labels, preds, nbrs, tau=0.6):
    """v1: assign a cause to every error under the given labels (clean or flipped).
    nbrs: (N, k) neighbour indices from knn(). The votes use the same labels, so
    flipped labels also contaminate the neighbours, as they would in practice.
    Returns (err indices, cause, a_y, a_p)."""
    err = np.flatnonzero(preds != labels)
    cause, a_y, a_p = assign(labels[err], preds[err], labels[nbrs[err]], tau)
    return err, cause, a_y, a_p


def suspicion_ranking(err_idx, a_p, s):
    """Review order for 'find wrong labels' (E2, "ours"): all errors by suspicion a_p,
    highest first; ties broken by classifier score s, highest first."""
    order = np.lexsort((-s, -a_p))
    return err_idx[order]


def recall_at(ranking, truth, budget):
    return len(set(ranking[:budget].tolist()) & truth) / max(len(truth), 1)


# ------------------------------------------------------------------ answer key (eval only)
def load_confirmed_errors(path=DATA / "cifar10_mturk.json"):
    """Confirmed CIFAR-10 test label errors: candidates where fewer than 3 of 5 MTurk
    workers chose the given label. Verify the field names against the file once;
    the expected structure is a list of records with 'id' and 'mturk' -> {'given': n}."""
    if not path.exists():
        return None
    recs = json.load(open(path))
    try:
        return {int(r["id"]) for r in recs if r["mturk"]["given"] < 3}
    except (KeyError, TypeError):
        print("! cifar10_mturk.json has an unexpected structure; first record:",
              recs[0] if isinstance(recs, list) else list(recs)[:3])
        return None


def register_model(name, out, dataset="cifar10"):
    """Add (or update) this model in web/data/manifest.json so the view lists it."""
    path = WEB / "manifest.json"
    manifest = json.load(open(path)) if path.exists() else {"datasets": []}
    ds = next((d for d in manifest["datasets"] if d["id"] == dataset), None)
    if ds is None:
        ds = {"id": dataset, "name": "CIFAR-10", "sprite": {"url": "data/sprite.jpg", "cols": 100, "size": 32},
              "scale": "sqrt", "models": []}
        manifest["datasets"].insert(0, ds)
    mid = "".join(ch for ch in name.lower() if ch.isalnum()) or out
    entry = {"id": mid, "name": name, "file": f"data/{out}"}
    # update an existing entry in place (keeps the menu order, so the default model stays first)
    for k, m in enumerate(ds["models"]):
        if m["id"] == mid or m["file"] == entry["file"]:
            ds["models"][k] = entry
            break
    else:
        ds["models"].append(entry)
    json.dump(manifest, open(path, "w"), indent=2, ensure_ascii=False)
    print(f"registered '{name}' in {path}")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimator", choices=["zeroshot", "knn"], default="zeroshot")
    ap.add_argument("--k", type=int, default=10, help="neighbours (knn only)")
    ap.add_argument("--tau", type=float, default=0.6)
    ap.add_argument("--probs", default="test_probs.npy", help="classifier probabilities in data/ (any model)")
    ap.add_argument("--out", default=None,
                    help="output file name in web/data/ (default cifar10.json for zeroshot; "
                         "the knn baseline exports only when --out is given, so it never overwrites the view's data)")
    ap.add_argument("--name", default="ResNet20", help="model name shown in the view (added to web/data/manifest.json)")
    ap.add_argument("--no-export", action="store_true")
    a = ap.parse_args()
    if a.out is None:
        if a.estimator == "knn" and not a.no_export:
            print("v1 (knn) is the comparison baseline: not exporting. Pass --out <file>.json to export it.")
            a.no_export = True
        a.out = "cifar10.json"

    y = np.load(DATA / "test_labels.npy")
    probs = np.load(DATA / a.probs)
    emb = np.load(DATA / "clip_test.npy").astype(np.float32)
    p, s = probs.argmax(1), probs.max(1)

    zs, nbrs = None, None
    if a.estimator == "zeroshot":
        zs = zero_shot_probs(emb, np.load(DATA / "clip_text.npy"), float(np.load(DATA / "clip_logit_scale.npy")))
        print(f"CLIP zero-shot accuracy {(zs.argmax(1) == y).mean():.4f}")
        err, cause, a_y, a_p = triage_zeroshot(y, p, zs, a.tau)
    else:
        knn_path = DATA / "clip_knn50.npy"
        if knn_path.exists():
            nbrs_all = np.load(knn_path)[:, :a.k]
        else:
            nbrs50 = knn(emb, 50)
            np.save(knn_path, nbrs50)
            nbrs_all = nbrs50[:, :a.k]
        err, cause, a_y, a_p = triage(y, p, nbrs_all, a.tau)
        nbrs = nbrs_all[err]
    print(f"accuracy {1 - len(err) / len(y):.4f}, {len(err)} errors")
    for c in CAUSES:
        print(f"  {c:9s} {np.sum(cause == c):5d}")

    # quick checks against the real label errors (eval only, never fed back into the rule)
    truth = load_confirmed_errors()
    if truth is not None:
        hit = [i for i in truth if i in set(err.tolist())]
        print(f"confirmed label errors: {len(truth)}, of which misclassified by ResNet: {len(hit)}")
        pos = {int(i): j for j, i in enumerate(err)}
        print("  their assigned causes:",
              {c: int(sum(cause[pos[i]] == c for i in hit)) for c in CAUSES})
        ours = suspicion_ranking(err, a_p, s[err])
        print(f"  recall@50  suspicion   {recall_at(ours, truth, 50):.3f}")
        print(f"  recall@50  score-based {recall_at(err[np.argsort(-s[err])], truth, 50):.3f}")
        try:
            # full ranking of all 10k images (lowest label quality first), not find_label_issues,
            # which returns only the flagged subset and would cap cleanlab's recall at large budgets
            from cleanlab.rank import get_label_quality_scores
            cl = np.argsort(get_label_quality_scores(y, probs))
            print(f"  recall@50  cleanlab    {recall_at(cl, truth, 50):.3f}")
        except ImportError:
            print("  (pip install cleanlab for the cleanlab baseline)")

    if a.no_export:
        return
    items = [{"i": int(i), "y": int(y[i]), "p": int(p[i]), "s": round(float(s[i]), 3),
              "probs": [round(float(v), 3) for v in probs[i]]}
             for i in range(len(y))]
    if zs is not None:
        for i in range(len(y)):
            items[i]["zs"] = [round(float(v), 3) for v in zs[i]]
    for j, i in enumerate(err):
        items[i].update(cause=cause[j], a_y=round(float(a_y[j]), 3), a_p=round(float(a_p[j]), 3))
        if nbrs is not None:
            items[i]["nbrs"] = nbrs[j].tolist()
    WEB.mkdir(parents=True, exist_ok=True)
    meta = {"estimator": a.estimator, "tau": a.tau, **({"k": a.k} if a.estimator == "knn" else {})}
    with open(WEB / a.out, "w") as f:
        json.dump({"classes": CLASSES, "params": meta, "items": items}, f)
    print(f"wrote {WEB / a.out}")
    register_model(a.name, a.out)


if __name__ == "__main__":
    main()
