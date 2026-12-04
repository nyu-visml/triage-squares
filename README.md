# Triage Squares: Is It the Model or the Data?

DS-GA 3001 Visualization for Machine Learning · Final project
Qixin Fu (qf2078) · Wenshan Zhang (wz3191)

Triage Squares extends **Squares** (Ren et al., IEEE TVCG 2017) so that every misclassified
instance is attributed to a likely cause — **suspected label error**, **ambiguous**, or
**model weakness (residual)** — by asking an independent judge, CLIP, for a second opinion.
The system is model-agnostic: it needs the images, their labels, the class names and the
classifier's output probabilities (no model weights). The main analysis set is the CIFAR-10
test set (10,000 images); ResNet20 is the classifier being diagnosed.

## Pipeline

```
CIFAR-10 test ──► ResNet20 (any classifier) ──► class probabilities, prediction p, score s ─┐
        │                                                                                  ├─► rule ─► web/data/cifar10.json ─► D3 view
        └────────► CLIP ViT-B/32 zero-shot (class names only) ──► support for y and for p ─┘
Answer keys (CIFAR-10H, confirmed label errors, synthetic flips) ──► evaluation only
```

The system never sees the answer keys; they are used only in the evaluation.

## Repository layout

| Path | What it is |
| --- | --- |
| `notebooks/01_mnist_export.py` | MNIST (7×7) random forest + SVM → JSON, only to validate our Squares implementation |
| `notebooks/02_cifar_features.py` | Run once on Colab (GPU): ResNet20 probabilities, CLIP image features, thumbnail sprite, answer keys |
| `notebooks/02c_second_model.py` | Colab: probabilities of a second CIFAR-10 classifier (default ResNet56) for model comparison |
| `notebooks/02b_clip_text.py` | CLIP zero-shot class embeddings from the class names (seconds, CPU is fine) |
| `notebooks/03_triage.py` | Judge + decision rule → `web/data/cifar10.json`; quick checks and cleanlab baseline |
| `notebooks/03b_compare_estimators.py` | v1 vs v2 against CIFAR-10H on a dev / holdout split (evaluation only) |
| `notebooks/04_eval.ipynb` | Evaluation E1–E4 and sensitivity analysis (to be added) |
| `web/` | D3 Squares view (`index.html` with inline styles, `squares.js`) and the JSON it reads |
| `data/` | Raw data and `.npy` features — **not tracked by git**; download them from the [data-v2 release](https://github.com/nyu-visml/triage-squares/releases/tag/data-v2) |
| `results/` | Figures for the report |

## Decision rule

For each misclassified test image with label `y` and prediction `p`, the judge gives a support
for the label, `a_y`, and for the prediction, `a_p`. One rule for every judge:

```
if a_p >= tau    -> suspected label error   (the judge sides with the prediction)
elif a_y >= tau  -> model weakness          (the judge sides with the label; residual)
else             -> ambiguous               (the judge is unsure, or favours a third class)
default: tau = 0.6
```

`a_p` is also the suspicion score: errors are reviewed by `a_p`, highest first (ties broken by the
classifier score `s`). The score `s` itself is not used to assign causes. With tau > 0.5 the three
categories are mutually exclusive; at tau = 0.5 a tie between label and prediction counts as ambiguous.

**Judges** (`--estimator`):

- **v2, zero-shot (default).** `a` = CLIP zero-shot probabilities: the image embedding is compared
  with text embeddings of the class names, averaged over the 18 CIFAR-10 prompt templates of the
  CLIP paper. It uses no labels, so it cannot inherit label noise, and needs no training on a new
  dataset — only class names.
- **v1, neighbour vote.** `a` = fraction of the `k` nearest *other* test images in CLIP space whose
  label is `y` / `p` (default k = 10). In synthetic-flip experiments the neighbours carry the flipped
  labels too.

v2 replaced v1 after v1's suspected label errors were checked against CIFAR-10H: many were images
humans label as given (e.g. #7214, a ragdoll cat; #7559, a ship seen from above). The choice was made
on a random dev half of the test set and confirmed once on the holdout half (`03b_compare_estimators.py`).

Sensitivity is checked over tau ∈ {0.5, 0.6, 0.7, 0.8} (and k ∈ {5, 10, 20, 50} for v1).

## How to run

```bash
pip install -r requirements.txt

# Phase 1 – MNIST baseline (local)
# python notebooks/01_mnist_export.py

# Data shortcut – skip Phases 2/2b/2c: download triage-squares-data.zip from the data-v2 release
#   (https://github.com/nyu-visml/triage-squares/releases/tag/data-v2) and run
#   unzip triage-squares-data.zip -d data/

# Phase 2 – upload 02_cifar_features.py to Colab (GPU runtime), run it,
#           download phase2_outputs.zip and unzip it in the repository root

# Phase 2c – a second classifier for side-by-side comparison (Colab, about a minute)
# python 02c_second_model.py cifar10_resnet56   -> data/test_probs_resnet56.npy

# Phase 2b – zero-shot class embeddings (local or Colab)
# python notebooks/02b_clip_text.py

# Phase 3 – cause assignment (local)
# python notebooks/03_triage.py                         # v2 zero-shot, tau = 0.6
# python notebooks/03_triage.py --estimator knn --k 10  # v1 baseline: checks only, no export
# python notebooks/03_triage.py --probs test_probs_resnet56.npy --out cifar10_resnet56.json --name ResNet56
#   (each export is registered in web/data/manifest.json and appears in the Model menu)

# View
cd web && python -m http.server 8000   # open http://localhost:8000
#   toolbar: dataset, model, optional second model to compare with, Original Squares / Triage
#   view, box width (URL: ?ds=mnist&m=rf&vs=svm, ?view=original, ?scale=linear)
```

## Data sources

- CIFAR-10 — https://www.cs.toronto.edu/~kriz/cifar.html
- Pretrained ResNet20 — https://github.com/chenyaofo/pytorch-cifar-models
- CLIP ViT-B/32 — https://huggingface.co/openai/clip-vit-base-patch32
- CIFAR-10H — https://github.com/jcpeterson/cifar-10h
- Validated label errors — https://github.com/cleanlab/label-errors

## Status

- [x] Phase 1 · Baseline Squares on MNIST
- [x] Phase 2 · CIFAR-10 predictions and CLIP features
- [x] Phase 3 · Cause assignment + cleanlab baseline
- [ ] Phase 4 · Cause-aware view
- [ ] Phase 5 · Evaluation (E1–E4, sensitivity) and case studies
- [ ] Phase 6 · Final report and demo
