"""Phase 2: run ONCE on Google Colab with a GPU runtime (T4 is enough).

Writes into ./data:
  test_labels.npy      (10000,)       CIFAR-10 test labels (the single label per image)
  test_probs.npy       (10000, 10)    ResNet20 softmax probabilities on the test set
  clip_test.npy        (10000, 512)   CLIP ViT-B/32 image features, L2-normalised
  cifar10h-probs.npy   (10000, 10)    answer key: human label distribution (eval only)
  cifar10_mturk.json                  answer key: validated label errors (eval only)
and web/data/sprite.jpg (100 x 100 grid of 32x32 test thumbnails, row-major by index).
Only the test set is needed: neighbours are found among the other test images.

At the end everything is zipped into phase2_outputs.zip; download that one file and unzip it
in the repository root (it contains data/... and web/data/sprite.jpg).
"""
import os
import urllib.request

import numpy as np
import torch
import torchvision
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader
from transformers import CLIPModel, CLIPProcessor

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT = "data"
WEB = "web/data"
os.makedirs(OUT, exist_ok=True)
os.makedirs(WEB, exist_ok=True)
print("device:", DEV)

# ---------------------------------------------------------------- datasets
raw_test = torchvision.datasets.CIFAR10(OUT, train=False, download=True)
np.save(f"{OUT}/test_labels.npy", np.array(raw_test.targets))

# ---------------------------------------------------------------- ResNet20
# Normalisation used in the model author's training config. Forgetting it ruins accuracy.
norm = T.Compose([T.ToTensor(),
                  T.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010])])
model = torch.hub.load("chenyaofo/pytorch-cifar-models", "cifar10_resnet20",
                       pretrained=True, trust_repo=True).to(DEV).eval()


@torch.no_grad()
def run_resnet():
    ds = torchvision.datasets.CIFAR10(OUT, train=False, transform=norm)
    probs = [model(x.to(DEV)).softmax(1).cpu() for x, _ in DataLoader(ds, batch_size=500, num_workers=2)]
    return torch.cat(probs).numpy()


test_probs = run_resnet()
acc = (test_probs.argmax(1) == np.array(raw_test.targets)).mean()
print(f"ResNet20 test accuracy: {acc:.4f}  (expect ~0.92; much lower => check normalisation)")
np.save(f"{OUT}/test_probs.npy", test_probs.astype(np.float32))

# ---------------------------------------------------------------- CLIP
clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEV).eval()
proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")


@torch.no_grad()
def run_clip(dataset, bs=256):
    out = []
    for start in range(0, len(dataset), bs):
        imgs = [dataset[i][0] for i in range(start, min(start + bs, len(dataset)))]
        inputs = proc(images=imgs, return_tensors="pt").to(DEV)
        f = clip.get_image_features(**inputs)
        if not torch.is_tensor(f):          # newer transformers return an output object
            f = f.pooler_output
        out.append(torch.nn.functional.normalize(f, dim=-1).cpu())
    return torch.cat(out).numpy().astype(np.float32)


np.save(f"{OUT}/clip_test.npy", run_clip(raw_test))
print("CLIP features saved")

# ---------------------------------------------------------------- thumbnail sprite
sprite = Image.new("RGB", (3200, 3200))
for i in range(10000):
    sprite.paste(raw_test[i][0], ((i % 100) * 32, (i // 100) * 32))
sprite.save(f"{WEB}/sprite.jpg", quality=90)

# ---------------------------------------------------------------- answer keys (eval only)
urllib.request.urlretrieve(
    "https://raw.githubusercontent.com/jcpeterson/cifar-10h/master/data/cifar10h-probs.npy",
    f"{OUT}/cifar10h-probs.npy")
urllib.request.urlretrieve(
    "https://raw.githubusercontent.com/cleanlab/label-errors/main/mturk/cifar10_mturk.json",
    f"{OUT}/cifar10_mturk.json")

# ---------------------------------------------------------------- sanity checks + one zip to download
mturk = __import__("json").load(open(f"{OUT}/cifar10_mturk.json"))
print("confirmed label errors (given < 3 of 5):", sum(r["mturk"]["given"] < 3 for r in mturk), "(expect 54)")
print("CIFAR-10H shape:", np.load(f"{OUT}/cifar10h-probs.npy").shape, "(expect (10000, 10))")
import zipfile
with zipfile.ZipFile("phase2_outputs.zip", "w") as z:
    for f in ["test_labels.npy", "test_probs.npy", "clip_test.npy", "cifar10h-probs.npy", "cifar10_mturk.json"]:
        z.write(f"{OUT}/{f}")
    z.write(f"{WEB}/sprite.jpg")
print("done -> download phase2_outputs.zip")
