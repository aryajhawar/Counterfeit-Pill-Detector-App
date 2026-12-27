"""Learn to compare two close candidates without using the test split."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from pill_recognition.models.compare_v9 import HeadToHead
from pill_recognition.training.v9_features import train_examples, head_inputs, v8_shortlist
from pill_recognition.training.train_imprint_v9 import REAL_OCR
from pill_recognition.training.v7_features import WEIGHTS, DATA
from pill_recognition.training.train_pill_v7 import CHECKPOINT as V7
from pill_recognition.training.v8_features import OCR

CHECKPOINT = WEIGHTS / "pill_comparator_v9.pth"


def dependencies():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (V7, OCR, REAL_OCR)}


def train_epoch(model, optimizer, inputs):
    model.train()
    total = 0.
    for idx in torch.randperm(len(inputs[0])).split(64):
        maps, features = [x[idx] for x in inputs]
        # Balance which slot contains the true ID, including in augmentation.
        reverse = torch.rand(len(idx)) < .5
        maps[reverse] = maps[reverse].flip(1)
        features[reverse] = features[reverse].flip(1)
        optimizer.zero_grad(set_to_none=True)
        logits = model(maps, features)
        loss = F.binary_cross_entropy_with_logits(logits, (~reverse).float())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
        optimizer.step()
        total += loss.item() * len(idx)
    return total / len(inputs[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--output", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    torch.manual_seed(91)
    train, ids, visual = train_examples()
    training = head_inputs(train, ids, visual, args.workers, training=True)
    print("Training comparisons", len(training[0]))
    val, head, visual, _, scores = v8_shortlist(DATA / "val_pairs.csv", args.workers)
    if set(val.query.ids) & set(train.query.ids):
        raise ValueError("Consumer identities overlap between training and validation")
    valid = head_inputs(val, head[:, :2], visual, args.workers)
    gaps = torch.from_numpy(scores[:, 0] - scores[:, 1])
    hits = torch.from_numpy(head[:, :2] == val.targets[:, None])
    eligible = hits.any(1)
    print(f"V8 validation {hits[:,0].sum()}/{len(hits)}, top two contain {eligible.sum()}")
    model = HeadToHead()
    model.calibrate(training[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.03)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.00025)
    best = None
    for epoch in range(1, args.epochs+1):
        loss = train_epoch(model, optimizer, training)
        scheduler.step()
        model.eval()
        with torch.no_grad():
            pred = model(*valid)
        for weight in (.015, .03, .06, .12, .24):
            margin = gaps + weight * pred
            correct = torch.where(margin < 0, hits[:, 1], hits[:, 0]).sum().item()
            bce = F.binary_cross_entropy_with_logits(
                (margin / weight)[eligible], hits[:, 0].float()[eligible])
            key = correct, -bce.item()
            if best is None or key > best:
                best = key
                args.output.parent.mkdir(exist_ok=True, parents=True)
                torch.save({"model": model.state_dict(), "weight": weight, "epoch": epoch,
                            "val_correct": correct, "depends": dependencies()}, args.output)
        if epoch == 1 or epoch % 4 == 0:
            print(f"Epoch {epoch} loss {loss:.3f}, best validation {best}, "
                  f"standalone comparator {torch.where(pred < 0, hits[:,1], hits[:,0]).sum().item()}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
