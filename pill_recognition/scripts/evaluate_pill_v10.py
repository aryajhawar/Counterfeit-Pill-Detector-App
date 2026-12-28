"""Evaluate one frozen V10 checkpoint on exact catalog ID retrieval."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pill_recognition.models.pill_matcher_v10 import StrokeMatcher, prior_scores, rerank
from pill_recognition.training.train_pill_v10 import combine, score, support
from pill_recognition.training.v10_features import CHECKPOINT, DATA, dependencies, prepare
from pill_recognition.training.v7_features import ROOT


def predict(csv_path, checkpoint=CHECKPOINT, workers=4):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if ck["depends"] != dependencies():
        raise ValueError("Upstream weights differ from V10 training")
    model = StrokeMatcher()
    model.load_state_dict(ck["model"])
    data, head, evidence, visual, scores, margin = prepare(csv_path, workers)
    base = prior_scores(scores, margin)
    final = combine(base, scores, support(evidence, visual), score(model, evidence, visual),
                    **ck["mix"])
    gap = np.diff(np.sort(final, axis=1)[:, -2:], axis=1).ravel()
    return data, rerank(head, base), rerank(head, final), gap


def report(data, before, after, gap, previous="previous", version="v10"):
    # Reinsert the unscored tail so even misses outside the shortlist have a rank.
    tail = np.stack([row[~np.isin(row, chosen)] for row, chosen in zip(data.order, before)])
    rows = pd.DataFrame(dict(pilltype_id=data.query.ids,
                             front_path=[p.relative_to(ROOT) for p in data.query.paths[:, 0]],
                             back_path=[p.relative_to(ROOT) for p in data.query.paths[:, 1]]))
    rows[version+"_top5"] = ["|".join(row) for row in data.gallery.ids[after[:, :5]]]
    rows[version+"_gap"] = gap
    for name, head in ((previous, before), (version, after)):
        order = np.column_stack([head, tail])
        if not np.all(np.sort(order, axis=1) == np.arange(len(data.gallery.ids))):
            raise ValueError("Incomplete gallery ranking")
        ranks = data.ranks(order)
        rows[name+"_rank"] = ranks
        rows[name+"_prediction"] = data.gallery.ids[head[:, 0]]
        for k in (1, 5):
            hits = int((ranks <= k).sum())
            print(f"{name} Top-{k}: {hits/len(rows):.2%} ({hits}/{len(rows)})")
    prior = rows[previous+"_rank"] == 1
    current = rows[version+"_rank"] == 1
    print("Corrected", int((~prior & current).sum()), "lost", int((prior & ~current).sum()))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs-csv", type=Path, default=DATA / "val_pairs.csv")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "evaluation")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Workers must be positive")
    ids = set(pd.read_csv(args.pairs_csv).pilltype_id)
    prior = ["train"] if args.pairs_csv.resolve() == (DATA/"val_pairs.csv").resolve() else ["train", "val"]
    for split in prior:
        if ids.intersection(pd.read_csv(DATA/f"{split}_pairs.csv").pilltype_id):
            raise ValueError(f"Query product IDs overlap with {split}")
    data, before, after, gap = predict(args.pairs_csv, args.checkpoint, args.workers)
    print(len(data.gallery.ids), "gallery IDs,", len(ids), "query IDs,", args.pairs_csv.name)
    rows = report(data, before, after, gap)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"pill_v10_{args.pairs_csv.stem}_results.csv"
    rows.to_csv(output, index=False)
    print("Saved", output)


if __name__ == "__main__":
    main()
