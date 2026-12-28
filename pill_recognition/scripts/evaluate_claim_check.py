"""Measure exact product identification and rejection of incorrect product claims."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pill_recognition.models.claim_check import ClaimVerifier
from pill_recognition.training.train_claim_check import CHECKPOINT, differences, finalists, upstream
from pill_recognition.training.train_pill_v7 import get_device
from pill_recognition.training.v7_features import ROOT, DATA
from pill_recognition.training.v9_features import setup


def rerank(head, margin):
    if len(head) != len(margin) or not np.isfinite(margin).all():
        raise ValueError("Expected one finite margin per query")
    after = head.copy()
    swap = margin < 0
    after[swap, :2] = head[swap, 1::-1]
    return after


def predict(csv_path, checkpoint, workers):
    setup()
    ck = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if ck["depends"] != upstream():
        raise ValueError("Upstream pill models have changed. Retrain the verifier.")
    device = get_device()
    model = ClaimVerifier().to(device)
    model.load_state_dict(ck["model"])
    data, head, inputs, base = finalists(csv_path, workers)
    delta = differences(model, inputs, device)
    margin = (base + ck["weight"] * delta).numpy()
    diagnostics = {
        "v9": rerank(head, base.numpy())[:, 0],
        "cnn_on_v8_finalists": rerank(head, delta.numpy())[:, 0],
    }
    return data, rerank(head, margin), margin, ck, diagnostics


def controlled_claims(data, seed=102):
    # Use labels to construct evaluation cases only, after inference is complete.
    correct = data.targets
    ids = np.unique(correct)
    if len(ids) < 2:
        raise ValueError("At least two products are required")
    positions = np.searchsorted(ids, correct)
    offset = np.random.default_rng(seed).integers(1, len(ids), size=len(correct))
    random = ids[(positions + offset) % len(ids)]
    wrong = data.order != correct[:, None]
    available = np.isin(data.order, ids)
    row = np.arange(len(correct))
    return {"random": random, "lookalike": data.order[row, (wrong & available).argmax(1)],
            "catalog_lookalike": data.order[row, wrong.argmax(1)]}


def metrics(predicted, correct, wrong):
    if (wrong == correct).any():
        raise ValueError("A negative must differ from the true reference")
    matched = int((predicted == correct).sum())
    rejected = int((predicted != wrong).sum())
    n = len(correct)
    return dict(accuracy=(matched+rejected)/(2*n), correct_claims_accepted=matched,
                incorrect_claims_rejected=rejected, incorrect_claims_accepted=n-rejected,
                sensitivity=rejected/n, specificity=matched/n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    data, head, margin, ck, diagnostics = predict(DATA/f"{args.split}_pairs.csv", args.checkpoint, args.workers)
    for earlier in (["train", "val"] if args.split == "test" else ["train"]):
        ids = pd.read_csv(DATA/f"{earlier}_pairs.csv").pilltype_id
        if set(data.query.ids) & set(ids):
            raise ValueError("Consumer identities overlap")
    predicted = head[:, 0]
    labels = data.gallery.ids
    summary = dict(task="product mismatch controls only", epoch=ck["epoch"], weight=ck["weight"],
                   queries=len(head), gallery=len(labels), unique_query_ids=len(set(data.query.ids)),
                   top1=float((predicted == data.targets).mean()),
                   top5=float((head[:, :5] == data.targets[:, None]).any(1).mean()))
    rows = pd.DataFrame(dict(pilltype_id=data.query.ids, predicted=labels[predicted],
                            front=[p.relative_to(ROOT) for p in data.query.paths[:, 0]],
                            back=[p.relative_to(ROOT) for p in data.query.paths[:, 1]],
                            absolute_margin=np.abs(margin)))
    for name, pred in diagnostics.items():
        summary[name+"_top1"] = float((pred == data.targets).mean())
        rows[name+"_prediction"] = labels[pred]
    for name, wrong in controlled_claims(data, 102 if args.split == "test" else 101).items():
        rows[name+"_claim"] = labels[wrong]
        rows[name+"_flagged"] = predicted != wrong
        summary[name] = metrics(predicted, data.targets, wrong)
    out = ROOT/"evaluation/screening"
    out.mkdir(exist_ok=True, parents=True)
    rows.to_csv(out/f"pill_claim_{args.split}.csv", index=False)
    report = json.dumps(summary, indent=2)
    (out/f"pill_claim_{args.split}.json").write_text(report+"\n")
    print(report)


if __name__ == "__main__":
    main()
