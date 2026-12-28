"""Transfer learning with fixed CNNs and validation-only model selection."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from torch.nn import functional as F

from pill_recognition.data.pill_dataset import image_transform
from package_analysis.models.packaging_cnn import PackagingScreen
from pill_recognition.models.pill_screen import PillScreen

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "pill_recognition"
PACKAGE = REPO / "package_analysis"
DATA = ROOT / "data/processed"
WEIGHTS = ROOT / "weights"
SPLITS = ("train", "val", "test")
V5 = WEIGHTS / "pill_cnn_metric_v5.pth"


def network(task, initialize=True):
    if task == "package":
        model = PackagingScreen(pretrained=initialize)
    elif task in ("pill", "mismatch"):
        model = PillScreen(compare=task == "mismatch")
        if initialize:
            model.encoder.load_state_dict(torch.load(V5, map_location="cpu", weights_only=True))
    else:
        raise ValueError("Unknown task")
    model.encoder.requires_grad_(False)
    return model.eval()


def picture(path, root=ROOT):
    with Image.open(root / path) as im:
        return image_transform(ImageOps.exif_transpose(im).convert("RGB"))


@torch.no_grad()
def extract(model, paths, *, root=ROOT):
    """Encode each image once even when the same reference is used for many queries."""
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device).eval()
    paths = sorted(set(paths))
    vectors = {}
    for start in range(0, len(paths), 48):
        batch = paths[start:start+48]
        x = torch.stack([picture(p, root) for p in batch]).to(device)
        y = model.encoder.encode(x) if isinstance(model, PillScreen) else model.encode(x)
        vectors.update(zip(batch, y.cpu()))
    model.cpu()
    return vectors


def report(y, score, threshold):
    tn, fp, fn, tp = map(int, confusion_matrix(y, score >= threshold, labels=[0, 1]).ravel())
    return dict(n=len(y), accuracy=(tp+tn)/len(y), sensitivity=tp/(tp+fn),
                specificity=tn/(tn+fp), auc=float(roc_auc_score(y, score)),
                tn=tn, fp=fp, fn=fn, tp=tp)


def select_threshold(y, score):
    if not np.isfinite(score).all() or set(y) != {0, 1}:
        raise ValueError("Expected finite scores and both validation classes")
    fpr, tpr, thresholds = roc_curve(y, score, drop_intermediate=False)
    best = np.flatnonzero((tpr-fpr) == (tpr-fpr).max())
    return float(thresholds[best[np.argmin(abs(thresholds[best] - .5))]])


def fit(model, task, splits, name, source, epochs=35):
    """splits maps each split to (feature tensors, metadata including binary target)."""
    torch.manual_seed(104)
    x, rows = splits["train"]
    y = torch.tensor(rows.target.to_numpy(), dtype=torch.float32)
    vx, vr = splits["val"]
    vy = vr.target.to_numpy()
    pos_weight = (1-y).sum() / y.sum()
    opt = torch.optim.AdamW(model.head.parameters(), lr=.001, weight_decay=.01)
    best = None
    for epoch in range(1, epochs+1):
        model.head.train()
        for idx in torch.randperm(len(y)).split(64):
            opt.zero_grad(set_to_none=True)
            logits = model.classify(*(v[idx] for v in x))
            loss = F.binary_cross_entropy_with_logits(logits, y[idx], pos_weight=pos_weight)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = model.classify(*vx).sigmoid().numpy()
        quality = (roc_auc_score(vy, val), -np.mean((val-vy)**2))
        if best is None or quality > best[0]:
            best = quality, epoch, copy.deepcopy(model.head.state_dict()), val
    _, epoch, state, val = best
    model.head.load_state_dict(state)
    cutoff = select_threshold(vy, val)
    checkpoint = dict(task=task, source=source, threshold=cutoff, epoch=epoch, state=model.state_dict())
    project = PACKAGE if task == "package" else ROOT
    weights = project / "weights"
    weights.mkdir(exist_ok=True)
    torch.save(checkpoint, weights / f"{name}.pth")
    summary = dict(task=task, source=source, epoch=epoch, threshold=cutoff, train_count=len(y))
    out = project / "evaluation/screening"
    out.mkdir(exist_ok=True, parents=True)
    for split in splits:
        if split == "train":
            continue
        inputs, rows = splits[split]
        with torch.no_grad():
            scores = model.classify(*inputs).sigmoid().numpy()
        summary[split] = report(rows.target.to_numpy(), scores, cutoff)
        rows.assign(score=scores, flagged=(scores >= cutoff).astype(int)).to_csv(
            out / f"{name}_{split}.csv", index=False)
    result = json.dumps(summary, indent=2, allow_nan=False)
    (out / f"{name}.json").write_text(result+"\n")
    print(result)
