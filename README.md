# Triage Squares: Is It the Model or the Data?

DS-GA 3001 Visualization for Machine Learning, NYU, Fall 2026. Final project.
Wenshan Zhang (wz3191) and Qixin Fu (qf2078)

![Triage Squares diagnosing ResNet20 on the CIFAR-10 test set](docs/teaser.png)

When an image classifier gets an image wrong, the label may be wrong, the image may be
ambiguous, or the model may be wrong. Each case needs a different fix. Triage Squares extends
**Squares** (Ren et al., IEEE TVCG 2017) so that every misclassified test instance gets one of
three likely causes, namely **suspected label error**, **ambiguous**, or **model weakness**.
The cause comes from an independent judge, zero-shot CLIP, which sees only the image and the
class names. It never reads the dataset labels and shares nothing with the model under diagnosis.

The system is model-agnostic. It needs the images, their labels, the class names and the
classifier's output probabilities, but no model weights. We use it on the CIFAR-10 test set
(10,000 images) to diagnose two pretrained classifiers, ResNet20 and ResNet56.

## What the view adds to Squares

- **Cause bar.** A grey bar under each class column splits that column's errors by cause.
  Dark is suspected label error, medium is ambiguous, light is model weakness. Cause is encoded
  in lightness only, so the class colors and textures of Squares are unchanged.
- **Ordering inside bins.** Within each score bin, errors are ordered by cause, with suspected
  label errors next to the axis.
- **Highlight and table.** Clicking a cause segment highlights those errors and their outlines in
  the other columns, and lists them in a table. The table sorts by suspicion (default, for
  checking labels) or by classifier score (Squares' order, for studying model weaknesses).
- **Detail card.** Each row opens a card with the enlarged image, the classifier's ten class
  scores next to CLIP's ten class scores, the threshold, and one sentence explaining the cause.
- **Box width.** Linear or square root. Each dataset sets its default in `web/data/manifest.json`
  (square root for CIFAR-10, where errors are only about 7% of the data, and linear for MNIST).
- **Model comparison.** A second model is shown in a second panel. Both panels share one width
  scale, and the cause bars switch from shares to counts.
- **Original Squares view.** The same data can be shown without causes, as in the original paper.

## Pipeline

```
images ──► classifier under diagnosis (any model) ──► class probabilities, prediction p, score s ─┐
   │                                                                                             ├─► rule ─► web/data/*.json ─► D3 view
   └─────► CLIP ViT-B/32 zero-shot (image + class names only) ──► support for y (a_y) and p (a_p) ┘
Answer keys (CIFAR-10H, confirmed label errors, synthetic flips) ──► evaluation only
```

The system never sees the answer keys. They are used only in the evaluation.

## Decision rule

For each misclassified test image with label `y` and prediction `p`, the judge gives a support
for the label, `a_y`, and for the prediction, `a_p`. One rule for every judge:

```
if a_p >= tau    -> suspected label error   (the judge sides with the prediction)
elif a_y >= tau  -> model weakness          (the judge sides with the label)
else             -> ambiguous               (the judge is unsure, or favours a third class)
tau = 0.6, fixed before the evaluation
```

`a_p` is also the **suspicion** of an error. The table reviews errors by `a_p`, highest first, with
ties broken by the classifier score `s`. The score `s` itself is not used to assign causes.
With tau > 0.5 the three causes are mutually exclusive. A larger tau makes the rule stricter and
sends more errors to ambiguous.

**Judges** (`--estimator`):

- **v2, zero-shot (default).** `a` = CLIP zero-shot probabilities. The image embedding is compared
  with one text embedding per class, the mean over the 18 CIFAR-10 prompt templates published with
  CLIP, scaled by CLIP's learned logit scale (100) and passed through a softmax. It uses no labels,
  so it cannot inherit label noise, and a new dataset only needs its class names.
- **v1, neighbour vote (baseline).** `a` = fraction of the `k` nearest other test images in CLIP
  image space whose label is `y` or `p` (k = 10). The neighbours vote with dataset labels, so label
  noise flows into the judgment.

v2 replaced v1 after v1's suspected label errors were checked against CIFAR-10H. The choice was
made on a random dev half of the test set (seed 0) and confirmed once on the holdout half
(`03b_compare_estimators.py`).

## Results

All numbers are for ResNet20 on the CIFAR-10 test set with v2 and tau = 0.6, unless noted.
The full tables are in `results/`, produced by `notebooks/04_eval.py`.

| Experiment | Question | Result |
| --- | --- | --- |
| Clean data | How are the 741 errors split? | 63 suspected label errors, 242 ambiguous, 436 model weaknesses |
| E1 class-level diagnosis | n images of class a are relabelled b. Does the most frequent error pair point at (b, a)? All 90 pairs × 10 seeds | n = 20: Triage 89% [87, 91] vs Squares 2% [1, 3]. n = 30: 99.8% vs 2%. Squares needs n = 100 |
| E2 finding wrong labels | 3% of labels flipped, 5 seeds. Recall after k checks | k = 200: v2 60%, cleanlab 65%, score order 61%. k = 400: v2 88%, cleanlab 94%, score order 83% |
| E2 high-score errors | Among errors with s ≥ 0.9, how precise are the suspected label errors? | v2 87% vs 48% for all high-score errors (cleanlab 93% at the same budget) |
| E3 validity (holdout half) | Do the causes agree with CIFAR-10H? AUROC, bootstrap 95% CI | Human support for the label lower for label errors than model weaknesses: 0.78 [0.70, 0.87] (v1 0.73). Human entropy higher for ambiguous: 0.71 [0.65, 0.76] (v1 0.64). Label support higher for model weakness: 0.74 [0.68, 0.79] (v1 0.68) |
| Leakage | Flipped and misclassified images called model weakness | 4 of 1,487 (0.27%) |
| Sensitivity | tau from 0.5 to 0.8 | Conclusions unchanged. AUROC for label error vs model weakness stays between 0.72 and 0.77 on the dev half |

v2 is about as good as cleanlab at finding flipped labels, but it needs no retraining or
cross-validation and judges each error independently of the model under diagnosis. Its main gain
is at the class level (E1), where the original Squares view cannot tell a label problem from a
model problem.

## Repository layout

| Path | What it is |
| --- | --- |
| `notebooks/01_mnist_export.py` | MNIST (7×7) random forest + SVM → JSON, only to validate our Squares implementation |
| `notebooks/check_counts.py` | Checks that the view's per-class counts match scikit-learn's confusion matrix |
| `notebooks/02_cifar_features.py` | Run once on Colab (GPU): ResNet20 probabilities, CLIP image features, thumbnail sprite, answer keys |
| `notebooks/02b_clip_text.py` | CLIP zero-shot class embeddings from the class names (seconds, CPU is fine) |
| `notebooks/02c_second_model.py` | Colab: probabilities of a second CIFAR-10 classifier (default ResNet56) for model comparison |
| `notebooks/03_triage.py` | Judge + decision rule → `web/data/*.json`; quick checks and the cleanlab baseline |
| `notebooks/03b_compare_estimators.py` | v1 vs v2 against CIFAR-10H on a dev / holdout split |
| `notebooks/04_eval.py` | Evaluation E1–E3 and sensitivity analysis → `results/` |
| `web/` | D3 v7 view (`index.html`, `squares.js`), the JSON it reads and the thumbnail sprite |
| `results/` | CSV tables and figures of the evaluation |
| `docs/` | Images for this README |
| `data/` | Raw data and `.npy` features, **not tracked by git**. Download them from the [data-v2 release](https://github.com/nyu-visml/triage-squares/releases/tag/data-v2) |

## How to run

The exported JSON files are in the repository, so the view runs without any preprocessing:

```bash
cd web && python -m http.server 8000   # open http://localhost:8000
```

The toolbar sets the dataset, the model, an optional second model to compare with, Original
Squares or Triage view, and box width. The same settings work as URL parameters, for example
`?ds=cifar10&m=resnet20&vs=resnet56`, `?view=original`, `?scale=sqrt`, `?ds=mnist&m=rf`.

To reproduce everything:

```bash
pip install -r requirements.txt

# Phase 1, MNIST baseline (local)
python notebooks/01_mnist_export.py
python notebooks/check_counts.py

# Data shortcut: skip Phases 2, 2b and 2c. Download triage-squares-data.zip from the data-v2 release
#   (https://github.com/nyu-visml/triage-squares/releases/tag/data-v2) and run
unzip triage-squares-data.zip -d data/

# Phase 2, on Colab with a GPU runtime: run 02_cifar_features.py,
#   download phase2_outputs.zip and unzip it in the repository root
# Phase 2c, a second classifier (Colab, about a minute)
#   python 02c_second_model.py cifar10_resnet56   -> data/test_probs_resnet56.npy
# Phase 2b, zero-shot class embeddings (local or Colab)
#   python notebooks/02b_clip_text.py

# Phase 3, cause assignment (local)
python notebooks/03_triage.py                         # v2 zero-shot, tau = 0.6
python notebooks/03_triage.py --probs test_probs_resnet56.npy --out cifar10_resnet56.json --name ResNet56
python notebooks/03_triage.py --estimator knn --k 10  # v1 baseline, checks only, no export
#   each export is registered in web/data/manifest.json and appears in the Model menu

# Phase 5, evaluation (local)
python notebooks/03b_compare_estimators.py
python notebooks/04_eval.py e1
python notebooks/04_eval.py e2
python notebooks/04_eval.py e3              # dev half, free to rerun
python notebooks/04_eval.py e3 --holdout    # holdout half, run once
python notebooks/04_eval.py sens
```

To diagnose your own image classifier, provide its class probabilities for the test images
(`data/test_probs_<name>.npy`, one row per image) and run Phase 3 with `--probs`. For a new
dataset, CLIP needs only the new class names in `02b_clip_text.py`.

## Data and models

- CIFAR-10 test set: https://www.cs.toronto.edu/~kriz/cifar.html
- Pretrained ResNet20 and ResNet56: https://github.com/chenyaofo/pytorch-cifar-models
- CLIP ViT-B/32: https://huggingface.co/openai/clip-vit-base-patch32
- CIFAR-10H human labels: https://github.com/jcpeterson/cifar-10h
- Confirmed CIFAR-10 test label errors: https://github.com/cleanlab/label-errors
- MNIST: loaded through scikit-learn (`fetch_openml("mnist_784")`)

## Status

- [x] Phase 1 · Baseline Squares on MNIST
- [x] Phase 2 · CIFAR-10 predictions and CLIP features
- [x] Phase 3 · Cause assignment and cleanlab baseline
- [x] Phase 4 · Cause-aware view
- [x] Phase 5 · Evaluation (E1–E3, sensitivity) and case studies
- [x] Phase 6 · Final report and presentation

## References

- D. Ren, S. Amershi, B. Lee, J. Suh, J. D. Williams. Squares: Supporting interactive performance
  analysis for multiclass classifiers. IEEE TVCG 23(1), 2017.
- A. Radford et al. Learning transferable visual models from natural language supervision. ICML 2021.
- J. C. Peterson, R. M. Battleday, T. L. Griffiths, O. Russakovsky. Human uncertainty makes
  classification more robust. ICCV 2019.
- C. G. Northcutt, A. Athalye, J. Mueller. Pervasive label errors in test sets destabilize machine
  learning benchmarks. NeurIPS Datasets and Benchmarks 2021.
- C. G. Northcutt, L. Jiang, I. L. Chuang. Confident learning: Estimating uncertainty in dataset
  labels. JAIR 70, 2021.
