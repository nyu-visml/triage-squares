"""Compare the two cause estimators against CIFAR-10H, with a dev / holdout split (evaluation only).

  v1 (knn)      : support = vote fractions of the k = 10 nearest OTHER test images in CLIP space
  v2 (zeroshot) : support = CLIP zero-shot probabilities (class names only, no labels)
Both use the same rule and tau (03_triage.rule). v1 was found to call many images "label errors"
that humans label as given (e.g. #7214 a ragdoll cat, #7559 a ship seen from above).

Protocol: the 10,000 test images are split once at random (seed 0) into a dev half and a holdout
half. The estimator is chosen on dev; the holdout half is reported once (--holdout).
Primary criterion (threshold-free): AUROC of human support for the given label,
L = cifar10h[i, y], separating "suspected label error" (low L) from "model weakness" (high L),
with a bootstrap 95% CI.
"""
import argparse
import importlib.util
import warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore", category=RuntimeWarning)
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("triage", HERE / "03_triage.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
DATA = T.DATA


def auroc_low(pos, neg):
    """P(a positive has a LOWER value than a negative); 0.5 = chance."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], -np.r_[pos, neg])


def boot_ci(pos, neg, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    v = [auroc_low(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(n)]
    return np.nanpercentile(v, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--tau", type=float, default=0.6)
    ap.add_argument("--holdout", action="store_true", help="report on the holdout half (run once, at the end)")
    a = ap.parse_args()

    y = np.load(DATA / "test_labels.npy")
    probs = np.load(DATA / "test_probs.npy")
    p = probs.argmax(1)
    emb = np.load(DATA / "clip_test.npy").astype(np.float32)
    h = np.load(DATA / "cifar10h-probs.npy")

    split = np.random.default_rng(0).permutation(len(y))
    half = set((split[len(y) // 2:] if a.holdout else split[:len(y) // 2]).tolist())
    err = np.array([i for i in np.flatnonzero(p != y) if i in half])
    ye, pe, L = y[err], p[err], h[err, y[err]]
    print(f"{'HOLDOUT' if a.holdout else 'DEV'} half: {len(err)} errors; humans reject the given label "
          f"(L < 0.5) for {np.mean(L < 0.5):.1%} of them (base rate)\n")

    zs = T.zero_shot_probs(emb, np.load(DATA / "clip_text.npy"), float(np.load(DATA / "clip_logit_scale.npy")))
    nbrs = np.load(DATA / "clip_knn50.npy")[err, :a.k]
    cands = {"v1  CLIP kNN vote": T.assign(ye, pe, y[nbrs], a.tau)[1:],
             "v2  CLIP zero-shot": (zs[err, ye], zs[err, pe])}
    for name, (a_y, a_p) in cands.items():
        cause = T.rule(a_y, a_p, a.tau)
        print(f"== {name}")
        for c in T.CAUSES:
            m = cause == c
            print(f"   {c:9s} n={m.sum():3d}  median L={np.median(L[m]) if m.any() else float('nan'):.2f}  "
                  f"humans reject label={np.mean(L[m] < 0.5) if m.any() else float('nan'):.2f}")
        pos, neg = L[cause == "label"], L[cause == "model"]
        lo, hi = boot_ci(pos, neg)
        print(f"   AUROC suspected-label-error vs model-weakness on L: {auroc_low(pos, neg):.3f}  [{lo:.3f}, {hi:.3f}]")
        rej = (L < 0.5)[np.lexsort((-probs[err, pe], -a_p))]
        print(f"   humans reject label among top 25 / 50 by suspicion: {rej[:25].mean():.2f} / {rej[:50].mean():.2f}\n")


if __name__ == "__main__":
    main()
