"""Train on ePillID hard negatives. Select a checkpoint using validation only."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from pill_recognition.models.claim_check import ClaimVerifier
from pill_recognition.models.compare_v9 import HeadToHead
from pill_recognition.training.train_pill_v7 import get_device
from pill_recognition.training.train_pill_v9 import CHECKPOINT as V9, dependencies
from pill_recognition.training.v7_features import (DATA, WEIGHTS, ENCODER, Comparisons, Images,
                                                    candidate_features)
from pill_recognition.training.v9_features import setup, v8_shortlist, head_inputs

CHECKPOINT = WEIGHTS / "pill_claim_verifier.pth"


def upstream():
    return {**dependencies(), **{p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (V9, ENCODER)}}


def finalists(pairs_csv, workers):
    data, head, visual, _, scores = v8_shortlist(pairs_csv, workers)
    return compare_finalists(data, head, visual, scores, workers)


def compare_finalists(data, head, visual, scores, workers):
    ck = torch.load(V9, map_location="cpu", weights_only=True)
    if ck["depends"] != dependencies():
        raise ValueError("Incompatible V9 checkpoints")
    model = HeadToHead()
    model.load_state_dict(ck["model"])
    model.eval()
    maps, scalars = head_inputs(data, head[:, :2], visual, workers)
    with torch.no_grad():
        margin = torch.from_numpy(scores[:, 0] - scores[:, 1]) + ck["weight"] * model(maps, scalars)
    # Reuse registrations for the initial shortlist. OCR can add more candidates.
    selected = head[:, :2]
    matches = selected[:, :, None] == data.candidates[:, None, :]
    indices = np.arange(len(head))[:, None], matches.argmax(2)
    inputs = data.features[indices], data.patches[indices]
    missing = ~matches.any(2)
    if missing.any():
        # Recompute only the missing OCR finalists.
        from pill_recognition.models.imprint_v7 import compare_candidates
        from types import SimpleNamespace
        rows, cols = np.where(missing)
        ids = selected[rows, cols, None]
        query = SimpleNamespace(embeddings=data.query.embeddings[rows])
        local = np.stack([compare_candidates(data.query.paths[i], data.gallery.paths[j])
                          for i, j in zip(rows, ids)])
        extra = candidate_features(query, data.gallery, ids, local)
        for tensor, replacement in zip(inputs, extra):
            tensor[rows, cols] = replacement[:, 0]
    return data, head, inputs, margin


@torch.no_grad()
def differences(model, inputs, device):
    model.eval()
    scores = torch.cat([model(f.to(device), p.to(device)).cpu()
                        for f,p in zip(inputs[0].split(24), inputs[1].split(24))])
    return scores[:, 0] - scores[:, 1]


def train_epoch(model, train, optimizer, device):
    model.train()
    total = 0.
    for idx in torch.randperm(len(train.targets)).split(24):
        x = train.features[idx].to(device)
        patch = train.patches[idx].to(device)
        scores = model(x, patch)
        # Slot 0 is correct only in this training-only table. The other four are
        # mined from the entire catalog. Focus on the strongest impostor.
        margins = scores[:, 1:] - scores[:, :1]
        loss = F.softplus(margins).mean() + F.softplus(margins.amax(1)).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
        optimizer.step()
        total += loss.item() * len(idx)
    return total / len(train.targets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    if min(args.workers, args.epochs) < 1:
        parser.error("Expected positive epochs and workers")
    setup()
    torch.manual_seed(146)
    device = get_device()
    gallery = Images(DATA/"reference_gallery.csv", gallery=True)
    query = Images(DATA/"train_pairs.csv")
    train = Comparisons(query, gallery, 5, args.workers, training=True)
    print(len(train.targets), "train pairs,", len(train.targets)*4, "hard negatives,", device, flush=True)
    val, head, inputs, base = finalists(DATA/"val_pairs.csv", args.workers)
    if set(query.ids) & set(val.query.ids):
        raise ValueError("Training/validation product overlap")
    hits = torch.from_numpy(head[:, :2] == val.targets[:, None])
    eligible = hits.any(1)
    model = ClaimVerifier()
    model.calibrate(train.features)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.0001)
    best = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs+1):
        loss = train_epoch(model, train, optimizer, device)
        schedule.step()
        delta = differences(model, inputs, device)
        for weight in (0., .005, .01, .02, .04, .08):
            margin = base + weight * delta
            correct = int(torch.where(margin < 0, hits[:, 1], hits[:, 0]).sum())
            bce = F.binary_cross_entropy_with_logits(margin[eligible]*20, hits[eligible, 0].float())
            key = correct, -float(bce)
            if best is None or key > best:
                best = key
                torch.save(dict(model=model.state_dict(), epoch=epoch, weight=weight,
                                validation_correct=correct, depends=upstream()), args.output)
        print(f"Epoch {epoch} train loss {loss:.4f}, best validation {best[0]}/{len(head)}", flush=True)
    print("Saved", args.output)


if __name__ == "__main__":
    main()
