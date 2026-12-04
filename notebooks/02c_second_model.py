"""Phase 2c: probabilities of a second classifier on the CIFAR-10 test set, for side-by-side model
comparison (Squares' original use case). Run once on Colab (GPU), takes about a minute.

Usage:  python 02c_second_model.py [model]        default model: cifar10_resnet56
Writes data/test_probs_<short name>.npy (10000, 10), e.g. data/test_probs_resnet56.npy.
Then, locally:
  python notebooks/03_triage.py --probs test_probs_resnet56.npy --out cifar10_resnet56.json
"""
import os
import sys

import numpy as np
import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader

NAME = sys.argv[1] if len(sys.argv) > 1 else "cifar10_resnet56"
SHORT = NAME.replace("cifar10_", "")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT = "data"
os.makedirs(OUT, exist_ok=True)

norm = T.Compose([T.ToTensor(), T.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010])])
ds = torchvision.datasets.CIFAR10(OUT, train=False, download=True, transform=norm)
model = torch.hub.load("chenyaofo/pytorch-cifar-models", NAME, pretrained=True, trust_repo=True).to(DEV).eval()
with torch.no_grad():
    probs = torch.cat([model(x.to(DEV)).softmax(1).cpu() for x, _ in DataLoader(ds, batch_size=500)]).numpy()
acc = (probs.argmax(1) == np.array(ds.targets)).mean()
print(f"{NAME} test accuracy: {acc:.4f}")
np.save(f"{OUT}/test_probs_{SHORT}.npy", probs.astype(np.float32))
print(f"saved {OUT}/test_probs_{SHORT}.npy")
