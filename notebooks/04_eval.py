"""Phase 5: evaluation. Run locally after unzipping the data-v2 release into data/.

Usage:
  python notebooks/04_eval.py e1            # class-level diagnosis (synthetic class-pair flips)
  python notebooks/04_eval.py e2            # finding wrong labels (random 3% flips, review orders)
  python notebooks/04_eval.py e3            # causes vs human judgement, DEV half (debugging, free to rerun)
  python notebooks/04_eval.py e3 --holdout  # the same on the HOLDOUT half: run ONCE, report, change nothing
  python notebooks/04_eval.py sens          # sensitivity: v2 over tau, v1 over k x tau

Every experiment reuses the functions of 03_triage.py (rule, triage_zeroshot, ...); nothing here
re-implements the decision rule. Main classifier: ResNet20 (data/test_probs.npy). Judge: v2 zero-shot.
Outputs go to results/ (CSV with every trial + a summary, and figures for the report).

E1  Class-level diagnosis
  Question: if n images of class a are relabelled b, does the view point at the pair (label b, prediction a)?
  For every ordered pair (a, b), a != b (all 90, so no pair is hand-picked), every n in N_LIST and
  every seed: take n random images whose label is a, set their label to b, re-run triage_zeroshot
  (CLIP's zero-shot scores do not depend on labels, so only y changes), then count errors by
  (label, prediction):
    ours     = only errors assigned "suspected label error"
    Squares  = all errors (what the original Squares view shows)
  A trial is a hit if (b, a) is the single most frequent pair (ties count as misses).
  n = 0 is the control: how often each method "detects" a pair that was never injected.
  Seeds are nested: for a given (a, b, seed) the n images are the first n of one permutation,
  so a larger n always contains the smaller sets.

E2  Finding wrong labels
  Question: a reviewer checks images in the order a method suggests; after k checks, what fraction
  of the wrong labels has been found?
  Flip 3% of the test labels (300 images, each to a random other class), 5 seeds. Review orders:
    ours (v2)   errors by suspicion a_p, ties by score s (03_triage.suspicion_ranking)
    v1          the same with neighbour-vote a_p (k = 10; the flipped labels also enter the votes)
    score       errors by classifier score s (Squares' "confident errors are suspicious")
    random      errors in random order (floor)
    cleanlab    all 10,000 images by cleanlab.rank.get_label_quality_scores (full ranking)
    CLIP only   all 10,000 images by CLIP's support for the given label, zs[i, y], lowest first
                (no classifier at all: does restricting to the classifier's errors help?)
  Recall@k = found / all flipped images (also the ~1% that the classifier predicts as the new label
  and that no error-based order can see). k in K_LIST.
  Also reported: among errors with s >= 0.9, the precision of v2's suspected label errors vs the
  same number of cleanlab's top-ranked of those errors; and recall@50 of the 54 confirmed real
  label errors on the clean data (sanity check).

E3  Validity of the causes (CIFAR-10H, clean labels)
  Fixed before the holdout run (from the proposal / project update; nothing tuned on CIFAR-10H):
  Per error, from the ~51 human votes h (CIFAR-10H):
    L = h[y]              human support for the given label
    H = entropy of h      in bits (0 = unanimous, log2(10) = 3.32 = uniform)
  Human categories (may overlap, may leave an error in none of them; from the initial plan):
    humans: wrong label   top human class != y and its share >= 0.5
    humans: unsure        top human share < 0.7
    humans: agree         top human class == y and its share >= 0.9
  Reported per judge (v2 main, v1 contrast):
    3x3 table  system cause x human category (+ "none" and "in 2+ categories" = overlap)
    AUROC-1    L, suspected label error vs model weakness, label errors LOWER   (same as 03b)
    AUROC-2    H, ambiguous vs the other two causes, ambiguous HIGHER
    AUROC-3    L, model weakness vs the other two causes, model weakness HIGHER
    each with a bootstrap 95% CI (1000 resamples, positives and negatives resampled separately, seed 0)
    leakage    share of flipped AND misclassified images assigned "model weakness" (E2 flips, 5 seeds)
  The test set is split once at random (seed 0) into a dev half and a holdout half, exactly as in
  03b_compare_estimators.py. v2 was chosen on dev, so quantitative E3 results are reported on the
  holdout half only, computed once. The scatter of all 741 errors is descriptive only.

Sensitivity
  tau = 0.6 (and k = 10 for v1) were fixed before evaluation; this only shows whether the
  conclusions change for other reasonable values. Nothing is selected here.
  v2: tau in TAUS.  v1 (contrast): k in KS x tau in TAUS.  For every setting:
    counts     errors per cause on the clean data (all 741)
    E1         hit rate of our method at n = 10, 20, 30 (all 90 pairs x 10 seeds, as in E1)
    leakage    as in E3 (E2 flips, 5 seeds)
    AUROC-1..3 as in E3, on the DEV half only (the holdout half is not touched again)
  E2 is not repeated: its review order uses a_p only and does not depend on tau.
"""
import argparse
import csv
import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("triage", HERE / "03_triage.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
DATA, ROOT = T.DATA, T.ROOT
RESULTS = ROOT / "results"
C = T.CLASSES
K = len(C)

N_LIST = [0, 10, 20, 30, 50, 100]
SEEDS = 10
TAU = 0.6
HIT_LEVEL = 0.8          # "detected" in the pair grid = hit in at least 80% of the seeds


# ------------------------------------------------------------------ shared helpers
def load(probs_file="test_probs.npy"):
    y = np.load(DATA / "test_labels.npy")
    probs = np.load(DATA / probs_file)
    zs = T.zero_shot_probs(np.load(DATA / "clip_test.npy").astype(np.float32),
                           np.load(DATA / "clip_text.npy"),
                           float(np.load(DATA / "clip_logit_scale.npy")))
    return y, probs.argmax(1), probs.max(1), zs


def wilson(k, n, z=1.96):
    """Wilson score interval for k successes out of n."""
    if n == 0:
        return float("nan"), float("nan")
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def pair_counts(labels, preds):
    """10x10 matrix of error counts by (label, prediction)."""
    m = np.zeros((K, K), dtype=int)
    np.add.at(m, (labels, preds), 1)
    return m


def unique_top(m, b, a):
    """True if cell (b, a) is strictly larger than every other cell."""
    v = m[b, a]
    if v == 0:
        return False
    others = m.copy()
    others[b, a] = -1
    return v > others.max()


# ------------------------------------------------------------------ E1
def e1():
    y0, p, s, zs = load()
    err0, cause0, _, _ = T.triage_zeroshot(y0, p, zs, TAU)
    lab0 = cause0 == "label"
    print(f"clean data: {len(err0)} errors, {lab0.sum()} suspected label errors")
    nat_all = pair_counts(y0[err0], p[err0])
    nat_lab = pair_counts(y0[err0][lab0], p[err0][lab0])
    print(f"largest natural pair  Squares {nat_all.max()}  ours {nat_lab.max()}")

    by_class = [np.flatnonzero(y0 == c) for c in range(K)]
    rows = []
    for a in range(K):
        for b in range(K):
            if a == b:
                continue
            for seed in range(SEEDS):
                rng = np.random.default_rng([seed, a, b])
                perm = rng.permutation(by_class[a])
                for n in N_LIST:
                    if n == 0 and seed > 0:      # n = 0 is deterministic: one trial per pair
                        continue
                    idx = perm[:n]
                    y = y0.copy()
                    y[idx] = b
                    err, cause, _, _ = T.triage_zeroshot(y, p, zs, TAU)
                    lab = cause == "label"
                    m_all = pair_counts(y[err], p[err])
                    m_lab = pair_counts(y[err][lab], p[err][lab])
                    flipped = set(idx.tolist())
                    err_set = set(err.tolist())
                    lab_set = set(err[lab].tolist())
                    rows.append(dict(
                        a=C[a], b=C[b], n=n, seed=seed,
                        hit_ours=int(unique_top(m_lab, b, a)),
                        hit_squares=int(unique_top(m_all, b, a)),
                        cell_ours=int(m_lab[b, a]), cell_squares=int(m_all[b, a]),
                        # per-image view of the same trial
                        flipped_visible=len(flipped & err_set),      # became an error (p != new label)
                        flipped_as_label=len(flipped & lab_set),     # ... and judged a suspected label error
                    ))
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "e1_trials.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ---- summary over all 90 pairs
    summ = []
    print(f"\nE1 hit rate over all {K * (K - 1)} ordered pairs (95% Wilson CI); n = 0 is the false-alarm control")
    print(f"{'n':>4} {'trials':>6}  {'ours (v2)':>22}  {'original Squares':>22}  {'flipped seen':>12}  {'seen->label':>11}")
    for n in N_LIST:
        r = [x for x in rows if x["n"] == n]
        ho, hs = sum(x["hit_ours"] for x in r), sum(x["hit_squares"] for x in r)
        lo_o, hi_o = wilson(ho, len(r))
        lo_s, hi_s = wilson(hs, len(r))
        vis = sum(x["flipped_visible"] for x in r) / max(n * len(r), 1)
        asl = sum(x["flipped_as_label"] for x in r) / max(sum(x["flipped_visible"] for x in r), 1)
        summ.append(dict(n=n, trials=len(r), ours=ho / len(r), ours_lo=lo_o, ours_hi=hi_o,
                         squares=hs / len(r), squares_lo=lo_s, squares_hi=hi_s,
                         flipped_visible=vis if n else float("nan"),
                         visible_judged_label=asl if n else float("nan")))
        print(f"{n:>4} {len(r):>6}  {ho / len(r):6.3f} [{lo_o:.3f},{hi_o:.3f}]  "
              f"{hs / len(r):6.3f} [{lo_s:.3f},{hi_s:.3f}]  "
              + (f"{vis:12.3f}  {asl:11.3f}" if n else f"{'-':>12}  {'-':>11}"))
    with open(RESULTS / "e1_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)

    # ---- per pair: smallest n with hit rate >= HIT_LEVEL (None = not reached by n = 100)
    def min_n(key):
        g = np.full((K, K), np.nan)
        for a in range(K):
            for b in range(K):
                if a == b:
                    continue
                for n in N_LIST[1:]:
                    r = [x[key] for x in rows if x["a"] == C[a] and x["b"] == C[b] and x["n"] == n]
                    if np.mean(r) >= HIT_LEVEL:
                        g[a, b] = n
                        break
                else:
                    g[a, b] = np.inf
        return g
    g_ours, g_sq = min_n("hit_ours"), min_n("hit_squares")
    np.savetxt(RESULTS / "e1_min_n_ours.csv", g_ours, delimiter=",", fmt="%g", header=",".join(C))
    np.savetxt(RESULTS / "e1_min_n_squares.csv", g_sq, delimiter=",", fmt="%g", header=",".join(C))
    off = ~np.eye(K, dtype=bool)
    for name, g in [("ours", g_ours), ("Squares", g_sq)]:
        fin = g[off][np.isfinite(g[off])]
        print(f"pairs detected by n=100 ({name}): {len(fin)}/90; median smallest n "
              f"{np.median(fin) if len(fin) else float('nan'):g}")
    plot_e1(summ, g_ours, g_sq)


# ------------------------------------------------------------------ E2
K_LIST = [10, 25, 50, 100, 200, 400]
E2_SEEDS = 5
FLIP_RATE = 0.03
E2_KNN = 10
METHODS = ["ours (v2)", "v1 neighbour vote", "score", "cleanlab", "CLIP only", "random"]


def e2_orders(y, p, s, probs, zs, nbrs, rng):
    """Every review order for one set of (possibly flipped) labels. Returns {method: image indices}."""
    from cleanlab.rank import get_label_quality_scores
    err, cause, _, a_p = T.triage_zeroshot(y, p, zs, TAU)
    err1, _, _, a_p1 = T.triage(y, p, nbrs, TAU)
    return {
        "ours (v2)": T.suspicion_ranking(err, a_p, s[err]),
        "v1 neighbour vote": T.suspicion_ranking(err1, a_p1, s[err1]),
        "score": err[np.argsort(-s[err], kind="stable")],
        "cleanlab": np.argsort(get_label_quality_scores(y, probs), kind="stable"),
        "CLIP only": np.argsort(zs[np.arange(len(y)), y], kind="stable"),
        "random": rng.permutation(err),
    }, err, cause


def e2():
    y0, p, s, zs = load()
    probs = np.load(DATA / "test_probs.npy")
    nbrs = np.load(DATA / "clip_knn50.npy")[:, :E2_KNN]
    N = len(y0)
    n_flip = int(round(FLIP_RATE * N))
    rows, hs_rows = [], []
    for seed in range(E2_SEEDS):
        rng = np.random.default_rng([2, seed])
        idx = rng.choice(N, n_flip, replace=False)
        y = y0.copy()
        y[idx] = (y0[idx] + rng.integers(1, K, n_flip)) % K           # a random OTHER class
        truth = set(idx.tolist())
        orders, err, cause = e2_orders(y, p, s, probs, zs, nbrs, rng)
        visible = len(truth & set(err.tolist()))
        for m, o in orders.items():
            for k in K_LIST:
                rows.append(dict(seed=seed, method=m, k=k, recall=T.recall_at(o, truth, k)))
        rows.append(dict(seed=seed, method="(upper bound: flipped and misclassified)", k=0,
                         recall=visible / n_flip))

        # high-score errors (s >= 0.9): precision of v2's suspected label errors vs cleanlab, same budget
        from cleanlab.rank import get_label_quality_scores
        hi = err[s[err] >= 0.9]
        flagged = err[(cause == "label") & (s[err] >= 0.9)]
        q = get_label_quality_scores(y, probs)
        cl_top = hi[np.argsort(q[hi], kind="stable")][:len(flagged)]
        prec = lambda a: len(set(a.tolist()) & truth) / max(len(a), 1)
        hs_rows.append(dict(seed=seed, high_score_errors=len(hi), all_high_score_precision=prec(hi),
                            v2_flagged=len(flagged), v2_precision=prec(flagged),
                            cleanlab_same_budget_precision=prec(cl_top)))

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "e2_trials.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"E2: {n_flip} flipped labels (3%), {E2_SEEDS} seeds; Recall@k = found / all flipped, "
          f"mean [min, max] over seeds")
    ub = [r["recall"] for r in rows if r["k"] == 0]
    print(f"upper bound for error-based orders (flipped AND misclassified): {np.mean(ub):.3f}")
    print(f"{'method':>20} " + " ".join(f"{'@' + str(k):>8}" for k in K_LIST))
    summ = []
    for m in METHODS:
        line = []
        for k in K_LIST:
            v = [r["recall"] for r in rows if r["method"] == m and r["k"] == k]
            summ.append(dict(method=m, k=k, mean=np.mean(v), min=np.min(v), max=np.max(v)))
            line.append(f"{np.mean(v):8.3f}")
        print(f"{m:>20} " + " ".join(line))
    with open(RESULTS / "e2_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)

    print("\nhigh-score errors (s >= 0.9), mean over seeds:")
    for key in ["high_score_errors", "all_high_score_precision", "v2_flagged", "v2_precision",
                "cleanlab_same_budget_precision"]:
        print(f"  {key:32s} {np.mean([r[key] for r in hs_rows]):.3f}")
    with open(RESULTS / "e2_high_score.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hs_rows[0]))
        w.writeheader()
        w.writerows(hs_rows)

    # sanity check on real label errors (clean labels; 54 confirmed by MTurk)
    truth54 = T.load_confirmed_errors()
    orders, err, _ = e2_orders(y0, p, s, probs, zs, nbrs, np.random.default_rng(0))
    seen = len(truth54 & set(err.tolist()))
    print(f"\nsanity check: 54 confirmed real label errors, {seen} of them misclassified by ResNet20")
    print(f"{'method':>20} " + " ".join(f"{'@' + str(k):>8}" for k in K_LIST))
    real = []
    for m in METHODS:
        v = [T.recall_at(orders[m], truth54, k) for k in K_LIST]
        real += [dict(method=m, k=k, found=int(round(r * len(truth54))), recall=r) for k, r in zip(K_LIST, v)]
        print(f"{m:>20} " + " ".join(f"{int(round(r * len(truth54))):>5}/54" for r in v))
    with open(RESULTS / "e2_real54.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(real[0]))
        w.writeheader()
        w.writerows(real)
    plot_e2(summ, np.mean(ub))


# ------------------------------------------------------------------ E3
HUMAN_CATS = ["humans: wrong label", "humans: unsure", "humans: agree"]
CAUSE_NAME = {"label": "suspected label error", "ambiguous": "ambiguous", "model": "model weakness"}


def entropy_bits(h):
    h = np.clip(h, 1e-12, 1)
    return -(h * np.log2(h)).sum(1) * (h.max(1) < 1) + 0.0     # unanimous rows -> 0 exactly


def human_categories(h, y):
    top, share = h.argmax(1), h.max(1)
    return np.stack([(top != y) & (share >= 0.5),
                     share < 0.7,
                     (top == y) & (share >= 0.9)], axis=1)


def auroc(pos, neg, higher=True):
    """P(a positive scores higher than a negative), or lower if higher=False; 0.5 = chance."""
    from sklearn.metrics import roc_auc_score
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    v = np.r_[pos, neg] if higher else -np.r_[pos, neg]
    return roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], v)


def boot_ci(pos, neg, higher=True, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    v = [auroc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg)), higher) for _ in range(n)]
    return np.nanpercentile(v, [2.5, 97.5])


def e3_half(holdout):
    N = 10000
    split = np.random.default_rng(0).permutation(N)                 # identical to 03b
    return set((split[N // 2:] if holdout else split[:N // 2]).tolist())


def e3(holdout=False):
    tag = "holdout" if holdout else "dev"
    y, p, s, zs = load()
    h = np.load(DATA / "cifar10h-probs.npy")
    nbrs = np.load(DATA / "clip_knn50.npy")[:, :E2_KNN]
    half = e3_half(holdout)
    L_all, H_all = h[np.arange(len(y)), y], entropy_bits(h)
    judges = {"v2 zero-shot": T.triage_zeroshot(y, p, zs, TAU),
              "v1 neighbour vote": T.triage(y, p, nbrs, TAU)}

    out_rows, table_rows = [], []
    print(f"E3 on the {tag.upper()} half " + ("(run once; do not change any setting after this)" if holdout
                                              else "(debugging; quantitative results go on the holdout half)"))
    for jname, (err, cause, a_y, a_p) in judges.items():
        keep = np.array([i in half for i in err])
        e, c = err[keep], cause[keep]
        L, Hn = L_all[e], H_all[e]
        hc = human_categories(h[e], y[e])
        print(f"\n== {jname}: {len(e)} errors in this half; humans reject the label (L < 0.5) "
              f"for {np.mean(L < 0.5):.1%} (base rate)")
        print(f"   {'system cause':24s} {'n':>4}  {'med L':>5}  {'med H':>5}  "
              + "  ".join(f"{x:>19}" for x in HUMAN_CATS) + f"  {'none':>5}  {'2+ cats':>7}")
        for cz in T.CAUSES:
            m = c == cz
            k = hc[m]
            cnt = k.sum(0)
            none, multi = int((k.sum(1) == 0).sum()), int((k.sum(1) >= 2).sum())
            row = dict(judge=jname, half=tag, cause=CAUSE_NAME[cz], n=int(m.sum()),
                       median_L=float(np.median(L[m])) if m.any() else float("nan"),
                       median_H=float(np.median(Hn[m])) if m.any() else float("nan"),
                       **{x: int(v) for x, v in zip(HUMAN_CATS, cnt)}, none=none, in_2plus=multi)
            table_rows.append(row)
            pct = lambda v: f"{v:4d} ({v / max(m.sum(), 1):4.0%})"
            print(f"   {CAUSE_NAME[cz]:24s} {m.sum():>4}  {row['median_L']:5.2f}  {row['median_H']:5.2f}  "
                  + "  ".join(f"{pct(int(v)):>19}" for v in cnt) + f"  {none:>5}  {multi:>7}")
        tests = [("AUROC-1  L: label error < model weakness", L[c == "label"], L[c == "model"], False),
                 ("AUROC-2  H: ambiguous > other causes", Hn[c == "ambiguous"], Hn[c != "ambiguous"], True),
                 ("AUROC-3  L: model weakness > other causes", L[c == "model"], L[c != "model"], True)]
        for tname, pos, neg, hi in tests:
            v = auroc(pos, neg, hi)
            lo, up = boot_ci(pos, neg, hi)
            out_rows.append(dict(judge=jname, half=tag, test=tname, n_pos=len(pos), n_neg=len(neg),
                                 auroc=v, ci_lo=lo, ci_hi=up))
            print(f"   {tname:44s} {v:.3f}  [{lo:.3f}, {up:.3f}]   (n = {len(pos)} vs {len(neg)})")

    # leakage on the E2 flips (independent of the dev / holdout split: no CIFAR-10H involved)
    print("\nleakage (E2 flips, 3%, 5 seeds): flipped AND misclassified images assigned 'model weakness'")
    for jname in judges:
        leak, seen = 0, 0
        for seed in range(E2_SEEDS):
            rng = np.random.default_rng([2, seed])                       # identical to e2()
            idx = rng.choice(len(y), int(round(FLIP_RATE * len(y))), replace=False)
            yf = y.copy()
            yf[idx] = (y[idx] + rng.integers(1, K, len(idx))) % K
            err, cause, _, _ = (T.triage_zeroshot(yf, p, zs, TAU) if jname.startswith("v2")
                                else T.triage(yf, p, nbrs, TAU))
            pos = {int(i): j for j, i in enumerate(err)}
            hit = [pos[i] for i in idx.tolist() if i in pos]
            seen += len(hit)
            leak += int(np.sum(cause[hit] == "model"))
        out_rows.append(dict(judge=jname, half="all", test="leakage", n_pos=leak, n_neg=seen,
                             auroc=leak / seen, ci_lo=float("nan"), ci_hi=float("nan")))
        lo, up = wilson(leak, seen)
        print(f"   {jname:20s} {leak}/{seen} = {leak / seen:.3%}  (Wilson 95% [{lo:.3%}, {up:.3%}])")

    RESULTS.mkdir(exist_ok=True)
    for name, rows in [(f"e3_tests_{tag}.csv", out_rows), (f"e3_table_{tag}.csv", table_rows)]:
        with open(RESULTS / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    err, cause, _, _ = judges["v2 zero-shot"]
    plot_e3(L_all, H_all, err, cause, half, tag)


# ------------------------------------------------------------------ sensitivity
TAUS = [0.5, 0.6, 0.7, 0.8]
KS = [5, 10, 20, 50]
SENS_N = [10, 20, 30]


def e1_hits(judge, y0, p, n_list=SENS_N, seeds=SEEDS):
    """E1 hit rate of 'suspected label errors by pair' for a judge(y) -> (err, cause)."""
    by_class = [np.flatnonzero(y0 == c) for c in range(K)]
    hits = {n: 0 for n in n_list}
    trials = 0
    for a in range(K):
        for b in range(K):
            if a == b:
                continue
            for seed in range(seeds):
                perm = np.random.default_rng([seed, a, b]).permutation(by_class[a])   # identical to e1()
                trials += 1
                for n in n_list:
                    y = y0.copy()
                    y[perm[:n]] = b
                    err, cause = judge(y)
                    lab = cause == "label"
                    hits[n] += unique_top(pair_counts(y[err][lab], p[err][lab]), b, a)
    return {n: hits[n] / trials for n in n_list}


def leakage(judge, y0):
    leak = seen = 0
    for seed in range(E2_SEEDS):
        rng = np.random.default_rng([2, seed])                               # identical to e2()
        idx = rng.choice(len(y0), int(round(FLIP_RATE * len(y0))), replace=False)
        y = y0.copy()
        y[idx] = (y0[idx] + rng.integers(1, K, len(idx))) % K
        err, cause = judge(y)
        pos = {int(i): j for j, i in enumerate(err)}
        hit = [pos[i] for i in idx.tolist() if i in pos]
        seen += len(hit)
        leak += int(np.sum(cause[hit] == "model"))
    return leak / seen


def dev_aurocs(err, cause, L_all, H_all, half, ci):
    keep = np.array([i in half for i in err])
    e, c = err[keep], cause[keep]
    L, Hn = L_all[e], H_all[e]
    tests = [(L[c == "label"], L[c == "model"], False),
             (Hn[c == "ambiguous"], Hn[c != "ambiguous"], True),
             (L[c == "model"], L[c != "model"], True)]
    out = {}
    for j, (pos, neg, hi) in enumerate(tests, 1):
        out[f"auroc{j}"] = auroc(pos, neg, hi)
        if ci:
            out[f"auroc{j}_lo"], out[f"auroc{j}_hi"] = boot_ci(pos, neg, hi)
    return out


def sens():
    y0, p, s, zs = load()
    h = np.load(DATA / "cifar10h-probs.npy")
    nbrs50 = np.load(DATA / "clip_knn50.npy")
    L_all, H_all = h[np.arange(len(y0)), y0], entropy_bits(h)
    dev = e3_half(False)
    rows = []
    settings = [("v2", None, t) for t in TAUS] + [("v1", k, t) for k in KS for t in TAUS]
    for judge_name, k, tau in settings:
        if judge_name == "v2":
            judge = lambda y, tau=tau: T.triage_zeroshot(y, p, zs, tau)[:2]
        else:
            nb = nbrs50[:, :k]
            judge = lambda y, tau=tau, nb=nb: T.triage(y, p, nb, tau)[:2]
        err, cause = judge(y0)
        r = dict(judge=judge_name, k=k if k else "", tau=tau,
                 **{f"n_{c}": int((cause == c).sum()) for c in T.CAUSES})
        r.update({f"e1_hit_n{n}": v for n, v in e1_hits(judge, y0, p).items()})
        r["leakage"] = leakage(judge, y0)
        r.update(dev_aurocs(err, cause, L_all, H_all, dev, ci=(judge_name == "v2")))
        rows.append(r)
        print(f"{judge_name} k={str(k or '-'):>2} tau={tau:.1f}  label/amb/model "
              f"{r['n_label']:3d}/{r['n_ambiguous']:3d}/{r['n_model']:3d}  "
              f"E1@10/20/30 {r['e1_hit_n10']:.2f}/{r['e1_hit_n20']:.2f}/{r['e1_hit_n30']:.2f}  "
              f"leak {r['leakage']:.2%}  dev AUROC {r['auroc1']:.3f}/{r['auroc2']:.3f}/{r['auroc3']:.3f}")
    RESULTS.mkdir(exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda x: list(rows[0]).index(x) if x in rows[0] else 99)
    with open(RESULTS / "sensitivity.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    plot_sens([r for r in rows if r["judge"] == "v2"], [r for r in rows if r["judge"] == "v1"])


# ------------------------------------------------------------------ figures
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"          # categorical slots 1 and 2 (dataviz reference palette)


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_e1(summ, g_ours, g_sq):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm

    # --- hit rate vs n
    fig, ax = plt.subplots(figsize=(5.2, 3.8), dpi=200)
    n = [r["n"] for r in summ]
    for key, col, lab, mk in [("ours", BLUE, "Triage Squares (suspected label errors)", "o"),
                              ("squares", ORANGE, "Original Squares (all errors)", "s")]:
        v = [r[key] for r in summ]
        ax.fill_between(n, [r[key + "_lo"] for r in summ], [r[key + "_hi"] for r in summ],
                        color=col, alpha=0.15, linewidth=0)
        ax.plot(n, v, color=col, linewidth=2, marker=mk, markersize=5, label=lab)
    ax.set_xlabel("images of class a relabelled as b (n)", color=INK, fontsize=9)
    ax.set_ylabel("hit rate: (label b, pred a) is the top pair", color=INK, fontsize=9)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(n)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1,
              labelcolor=INK)
    ax.set_title("E1 · all 90 class pairs, 10 seeds each (95% Wilson CI)", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(RESULTS / "e1_hit_rate.png")
    plt.close(fig)

    # --- smallest n per pair (one sequential hue; '>100' in light grey)
    levels = N_LIST[1:]
    blues = ["#0d4a8f", "#1a63b8", "#257de0", "#6ea8ec", "#b7d3f6"]   # small n = dark = easy to detect
    cmap = ListedColormap(blues + ["#eeeeee"])
    norm = BoundaryNorm(np.arange(len(levels) + 2) - 0.5, cmap.N)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6), dpi=200)
    for ax, g, title in [(axes[0], g_ours, "Triage Squares"), (axes[1], g_sq, "Original Squares")]:
        code = np.full(g.shape, np.nan)
        for i, lv in enumerate(levels):
            code[g == lv] = i
        code[np.isinf(g)] = len(levels)
        ax.imshow(np.ma.masked_invalid(code), cmap=cmap, norm=norm)
        for a in range(K):
            for b in range(K):
                if a == b:
                    continue
                txt = ">100" if np.isinf(g[a, b]) else f"{int(g[a, b])}"
                dark = np.isfinite(g[a, b]) and g[a, b] <= 30
                ax.text(b, a, txt, ha="center", va="center", fontsize=6.5,
                        color="white" if dark else INK)
        ax.set_xticks(range(K), C, rotation=60, ha="right", fontsize=7.5, color=INK2)
        ax.set_yticks(range(K), C, fontsize=7.5, color=INK2)
        ax.set_xlabel("given (wrong) label b", fontsize=8.5, color=INK)
        ax.set_ylabel("true class a of the relabelled images", fontsize=8.5, color=INK)
        ax.set_title(f"{title}: smallest n detected in ≥{int(HIT_LEVEL * 100)}% of seeds",
                     fontsize=8.5, color=INK, loc="left")
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(RESULTS / "e1_pairs.png")
    plt.close(fig)
    print(f"figures: {RESULTS / 'e1_hit_rate.png'}, {RESULTS / 'e1_pairs.png'}")


def plot_e2(summ, upper):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # categorical slots in fixed order; random is the neutral floor (grey, dashed)
    style = {
        "ours (v2)":          ("#257de0", "o", "-",  "Triage Squares, v2 (errors by a_p)"),
        "score":              ("#f47230", "s", "-",  "classifier score s (errors)"),
        "cleanlab":           ("#00b894", "^", "-",  "cleanlab (all images)"),
        "CLIP only":          ("#f2a600", "D", "-",  "CLIP only, 1 − zs[y] (all images)"),
        "v1 neighbour vote":  ("#ee7fac", "v", "-",  "v1 neighbour vote (errors by a_p)"),
        "random":             ("#999999", None, "--", "random (errors)"),
    }
    fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=200)
    for m in ["ours (v2)", "score", "cleanlab", "CLIP only", "v1 neighbour vote", "random"]:
        col, mk, ls, lab = style[m]
        r = [x for x in summ if x["method"] == m]
        k = [x["k"] for x in r]
        ax.fill_between(k, [x["min"] for x in r], [x["max"] for x in r], color=col, alpha=0.15, linewidth=0)
        ax.plot(k, [x["mean"] for x in r], color=col, linewidth=2, linestyle=ls, marker=mk,
                markersize=4.5, label=lab)
    kk = np.geomspace(K_LIST[0], K_LIST[-1], 200)
    ax.plot(kk, np.minimum(kk / 300, 1), color="#191919", linewidth=0.8, linestyle=":",
            label="perfect order (every reviewed image is flipped)")
    ax.axhline(upper, color="#666666", linewidth=0.8, linestyle=":")
    ax.text(10, upper + 0.015, f"error-based orders cannot exceed {upper:.2f}", fontsize=7, color="#666666")
    ax.set_xscale("log")
    ax.set_xticks(K_LIST, [str(k) for k in K_LIST])
    ax.minorticks_off()
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("images reviewed (k, log scale)", fontsize=9, color=INK)
    ax.set_ylabel("Recall@k (flipped labels found / 300)", fontsize=9, color=INK)
    _style(ax)
    ax.set_title("E2 · random 3% label flips, 5 seeds (band = min–max)", fontsize=9, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2,
              labelcolor=INK)
    fig.tight_layout()
    fig.savefig(RESULTS / "e2_recall.png")
    plt.close(fig)
    print(f"figure: {RESULTS / 'e2_recall.png'}")


def plot_e3(L_all, H_all, err, cause, half, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col = {"label": "#257de0", "ambiguous": "#f47230", "model": "#00b894"}
    mk = {"label": "o", "ambiguous": "s", "model": "^"}
    fig = plt.figure(figsize=(10, 4.3), dpi=200)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1, 1])
    ax = fig.add_subplot(gs[0])
    rng = np.random.default_rng(0)
    for cz in ["model", "ambiguous", "label"]:                       # label errors drawn on top
        e = err[cause == cz]
        jit = rng.uniform(-0.008, 0.008, len(e))                        # L is a vote share: small jitter
        ax.scatter(L_all[e] + jit, H_all[e], s=14, color=col[cz], marker=mk[cz], alpha=0.75,
                   edgecolor="white", linewidth=0.5, label=f"{CAUSE_NAME[cz]} ({len(e)})")
    ax.set_xlabel("L = human support for the given label", fontsize=8.5, color=INK)
    ax.set_ylabel("H = human vote entropy (bits)", fontsize=8.5, color=INK)
    ax.set_title(f"All {len(err)} ResNet20 errors (descriptive)", fontsize=8.5, color=INK, loc="left")
    ax.set_xlim(-0.03, 1.03)
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3,
              labelcolor=INK, handletextpad=0.2, columnspacing=0.8)

    keep = np.array([i in half for i in err])
    e, c = err[keep], cause[keep]
    for j, (vals, lab) in enumerate([(L_all, "L (human support for the label)"),
                                     (H_all, "H (human vote entropy, bits)")]):
        ax = fig.add_subplot(gs[j + 1])
        data = [vals[e[c == cz]] for cz in T.CAUSES]
        bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=True,
                        medianprops=dict(color=INK, linewidth=1.5),
                        flierprops=dict(marker=".", markersize=3, markeredgecolor=INK2))
        for patch, cz in zip(bp["boxes"], T.CAUSES):
            patch.set_facecolor(col[cz])
            patch.set_alpha(0.55)
            patch.set_edgecolor(col[cz])
        short = {"label": "suspected\nlabel error", "ambiguous": "ambiguous", "model": "model\nweakness"}
        ax.set_xticks(range(1, 4), [f"{short[cz]}\n(n={int((c == cz).sum())})" for cz in T.CAUSES],
                      fontsize=6.5)
        ax.set_ylabel(lab, fontsize=8.5, color=INK)
        ax.set_title(f"{tag} half", fontsize=8.5, color=INK, loc="left")
        _style(ax)
    fig.tight_layout()
    fig.savefig(RESULTS / f"e3_{tag}.png")
    plt.close(fig)
    print(f"figure: {RESULTS / f'e3_{tag}.png'}")


def plot_sens(v2, v1):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col = {"label": "#257de0", "ambiguous": "#f47230", "model": "#00b894"}
    mk = {"label": "o", "ambiguous": "s", "model": "^"}
    tau = [r["tau"] for r in v2]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7), dpi=200)

    ax = axes[0]
    for cz in T.CAUSES:
        ax.plot(tau, [r[f"n_{cz}"] for r in v2], color=col[cz], marker=mk[cz], markersize=5, linewidth=2,
                label=CAUSE_NAME[cz])
    ax.set_ylabel("errors (of 741)", fontsize=8.5, color=INK)
    ax.set_title("Cause counts, clean labels", fontsize=8.5, color=INK, loc="left")

    ax = axes[1]
    seq = {10: "#b7d3f6", 20: "#6ea8ec", 30: "#1a63b8"}               # one hue, light -> dark = larger n
    for n in SENS_N:
        ax.plot(tau, [r[f"e1_hit_n{n}"] for r in v2], color=seq[n], marker="o", markersize=5, linewidth=2,
                label=f"n = {n}")
    ax.set_ylim(-0.02, 1.05)
    ax.set_ylabel("E1 hit rate (90 pairs × 10 seeds)", fontsize=8.5, color=INK)
    lk = max(r["leakage"] for r in v2)
    ax.set_title(f"Class-pair diagnosis · leakage ≤ {lk:.1%} at every τ", fontsize=8.5, color=INK, loc="left")

    ax = axes[2]
    names = [("auroc1", "label", "AUROC-1  L: label error vs model weakness"),
             ("auroc2", "ambiguous", "AUROC-2  H: ambiguous vs rest"),
             ("auroc3", "model", "AUROC-3  L: model weakness vs rest")]
    for key, cz, lab in names:
        ax.fill_between(tau, [r[key + "_lo"] for r in v2], [r[key + "_hi"] for r in v2],
                        color=col[cz], alpha=0.13, linewidth=0)
        ax.plot(tau, [r[key] for r in v2], color=col[cz], marker=mk[cz], markersize=5, linewidth=2, label=lab)
    ax.axhline(0.5, color=INK2, linewidth=0.8, linestyle=":")
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("AUROC vs CIFAR-10H (dev half)", fontsize=8.5, color=INK)
    ax.set_title("Agreement with humans (95% bootstrap CI)", fontsize=8.5, color=INK, loc="left")

    for ax in axes:
        ax.axvline(0.6, color=INK2, linewidth=0.8, linestyle="--")
        ax.set_xticks(TAUS)
        ax.set_xlabel("τ (dashed: default 0.6, fixed in advance)", fontsize=8, color=INK)
        _style(ax)
        ax.legend(frameon=False, fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, -0.2), labelcolor=INK)
    fig.tight_layout()
    fig.savefig(RESULTS / "sensitivity_v2.png")
    plt.close(fig)

    # v1 contrast: k x tau grids
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", ["#eef4fc", "#257de0", "#0d4a8f"])
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), dpi=200)
    for ax, key, title, vmin, vmax, fmt in [
            (axes[0], "n_label", "suspected label errors (of 741)", None, None, "{:.0f}"),
            (axes[1], "e1_hit_n20", "E1 hit rate at n = 20", 0, 1, "{:.2f}"),
            (axes[2], "auroc1", "AUROC-1 (dev half)", 0.5, 0.85, "{:.3f}")]:
        g = np.array([[next(r[key] for r in v1 if r["k"] == k and r["tau"] == t) for t in TAUS] for k in KS])
        im = ax.imshow(g, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(len(KS)):
            for j in range(len(TAUS)):
                v = g[i, j]
                frac = (v - im.norm.vmin) / max(im.norm.vmax - im.norm.vmin, 1e-9)
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7.5,
                        color="white" if frac > 0.55 else INK)
        ax.set_xticks(range(len(TAUS)), [f"{t:.1f}" for t in TAUS], fontsize=8, color=INK2)
        ax.set_yticks(range(len(KS)), [str(k) for k in KS], fontsize=8, color=INK2)
        ax.set_xlabel("τ", fontsize=8.5, color=INK)
        ax.set_ylabel("k neighbours", fontsize=8.5, color=INK)
        ax.set_title(f"v1 · {title}", fontsize=8.5, color=INK, loc="left")
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
        ax.add_patch(plt.Rectangle((TAUS.index(0.6) - 0.5, KS.index(10) - 0.5), 1, 1, fill=False,
                                   edgecolor=INK, linewidth=1.5))
    fig.tight_layout()
    fig.savefig(RESULTS / "sensitivity_v1.png")
    plt.close(fig)
    print(f"figures: {RESULTS / 'sensitivity_v2.png'}, {RESULTS / 'sensitivity_v1.png'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["e1", "e2", "e3", "sens"])
    ap.add_argument("--holdout", action="store_true", help="E3 only: report on the holdout half (run once)")
    a = ap.parse_args()
    if a.exp == "e3":
        e3(a.holdout)
    else:
        {"e1": e1, "e2": e2, "sens": sens}[a.exp]()


if __name__ == "__main__":
    main()
