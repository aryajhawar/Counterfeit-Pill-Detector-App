"""Evaluate the frozen V9 head on the first two V8 predictions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pill_recognition.models.compare_v9 import HeadToHead
from pill_recognition.training.train_pill_v9 import CHECKPOINT, dependencies
from pill_recognition.training.v7_features import ROOT, DATA
from pill_recognition.training.v9_features import setup, v8_shortlist, head_inputs


def decide(order, gaps, logits, weight):
    """A tie keeps V8's first choice. Lower-ranked entries are never moved."""
    if gaps.shape != (len(order),) or gaps.shape != logits.shape or (gaps < 0).any():
        raise ValueError("Expected one nonnegative V8 gap and one logit per pair")
    margin = gaps + weight * logits
    if not np.isfinite(margin).all():
        raise ValueError("Invalid comparison margin")
    after = order.copy()
    switches = margin < 0
    after[switches, :2] = order[switches, 1::-1]
    return after, margin


def evaluate(pairs_csv, checkpoint, workers):
    setup()
    ck = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if ck["depends"] != dependencies():
        raise ValueError("Upstream checkpoints changed. Retrain the V9 comparator.")
    model = HeadToHead()
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"Frozen epoch {ck['epoch']}, weight {ck['weight']}, split {pairs_csv.name}")
    data, head, visual, _, scores = v8_shortlist(pairs_csv, workers)
    tail = np.stack([row[~np.isin(row, chosen)] for row, chosen in zip(data.order, head)])
    before = np.column_stack([head, tail])
    features = head_inputs(data, head[:, :2], visual, workers)
    with torch.no_grad():
        logits = model(*features).numpy()
    gaps = scores[:, 0] - scores[:, 1]
    after, margin = decide(before, gaps, logits, ck["weight"])
    ids = data.gallery.ids
    results = pd.DataFrame({
        "pilltype_id": data.query.ids,
        "front_path": [p.relative_to(ROOT) for p in data.query.paths[:, 0]],
        "back_path": [p.relative_to(ROOT) for p in data.query.paths[:, 1]],
        "v8_score_gap": gaps, "comparator_logit": logits, "margin_for_v8_winner": margin,
        "swapped": margin < 0,
    })
    for name, order in (("v8", before), ("v9", after)):
        ranks = data.ranks(order)
        results[name + "_rank"] = ranks
        results[name + "_prediction"] = ids[order[:, 0]]
        results[name + "_top5"] = ["|".join(row) for row in ids[order[:, :5]]]
        for k in (1, 2, 5):
            hits = int((ranks <= k).sum())
            print(f"{name.upper()} Top-{k}: {100*hits/len(ranks):.2f}% ({hits}/{len(ranks)})")
    changed = results.swapped
    print(f"Swaps {changed.sum()}, corrected {(changed & (results.v9_rank == 1)).sum()}, "
          f"lost {(changed & (results.v8_rank == 1)).sum()}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs-csv", type=Path, default=DATA / "val_pairs.csv")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "evaluation")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    results = evaluate(args.pairs_csv, args.checkpoint, args.workers)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    output = args.output_dir / f"pill_v9_{args.pairs_csv.stem}_results.csv"
    results.to_csv(output, index=False)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
