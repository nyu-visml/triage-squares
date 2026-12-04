"""Phase 2b: CLIP zero-shot class embeddings (the v2 judge). Runs in seconds; GPU not needed.

Standalone. Writes into ./data:
  clip_text.npy         (10, 512) float32  for each class, the 18 CIFAR-10 prompt templates of the
                                           CLIP paper (openai/CLIP, data/prompts.md), each encoded
                                           and L2-normalised, then averaged and re-normalised
  clip_logit_scale.npy  ()                 CLIP's logit scale (about 100)
Zero-shot scores of the test images: softmax(logit_scale * clip_test @ clip_text.T), computed in
03_triage.py. Only class names are needed, no labels.
"""
import os

import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

OUT = "data"
os.makedirs(OUT, exist_ok=True)
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
TEMPLATES = [
    "a photo of a {}.", "a blurry photo of a {}.", "a black and white photo of a {}.",
    "a low contrast photo of a {}.", "a high contrast photo of a {}.", "a bad photo of a {}.",
    "a good photo of a {}.", "a photo of a small {}.", "a photo of a big {}.",
    "a photo of the {}.", "a blurry photo of the {}.", "a black and white photo of the {}.",
    "a low contrast photo of the {}.", "a high contrast photo of the {}.", "a bad photo of the {}.",
    "a good photo of the {}.", "a photo of the small {}.", "a photo of the big {}.",
]

clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

with torch.no_grad():
    rows = []
    for c in CLASSES:
        t = proc(text=[tpl.format(c) for tpl in TEMPLATES], return_tensors="pt", padding=True)
        f = clip.get_text_features(**t)
        f = f if torch.is_tensor(f) else f.pooler_output      # newer transformers return an object
        e = torch.nn.functional.normalize(f, dim=-1)
        rows.append(torch.nn.functional.normalize(e.mean(0), dim=-1))
    text = torch.stack(rows).numpy().astype(np.float32)
np.save(f"{OUT}/clip_text.npy", text)
np.save(f"{OUT}/clip_logit_scale.npy", np.array(clip.logit_scale.exp().item(), dtype=np.float32))
print("text embeddings:", text.shape, "logit scale", clip.logit_scale.exp().item())
