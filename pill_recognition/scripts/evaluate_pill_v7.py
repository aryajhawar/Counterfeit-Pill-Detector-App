"""Evaluate a fixed V7 checkpoint with the original full gallery."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pill_recognition.models.pill_matcher_v7 import PillMatcherV7, v6_prior, assignments
from pill_recognition.training.train_pill_v7 import get_device, predict, CHECKPOINT
from pill_recognition.training.v7_features import ROOT, DATA, ENCODER, Images, Comparisons


def evaluate(data, checkpoint, device):
    model = PillMatcherV7()
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    correction = predict(model, data, device)
    prior = v6_prior(data.features)
    scores = assignments(prior + checkpoint["weight"] * correction).amax(-1)
    if not torch.isfinite(scores).all():
        raise ValueError("V7 predictions contain nonfinite scores")
    v7 = data.rerank(scores)
    results = pd.DataFrame({"pilltype_id": data.query.ids,
                            "front_path": [p[0].relative_to(ROOT) for p in data.query.paths],
                            "back_path": [p[1].relative_to(ROOT) for p in data.query.paths]})
    for name, order in (("v5", data.order), ("v7", v7)):
        ranks = data.ranks(order)
        results[name + "_rank"] = ranks
        results[name + "_prediction"] = data.gallery.ids[order[:, 0]]
        for k in (1, 5):
            hits = int((ranks <= k).sum())
            print(f"{name.upper()} Top-{k}: {100*hits/len(ranks):.2f}% ({hits}/{len(ranks)})")
    results["v7_top5"] = ["|".join(row) for row in data.gallery.ids[v7[:, :5]]]
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gallery-csv", type=Path, default=DATA / "reference_gallery.csv")
    parser.add_argument("--pairs-csv", type=Path, default=DATA / "val_pairs.csv")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "evaluation")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    torch.set_num_threads(3)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if hashlib.sha256(ENCODER.read_bytes()).hexdigest() != checkpoint["encoder_sha256"]:
        raise ValueError("The V5 encoder has changed since V7 training")
    gallery = Images(args.gallery_csv, gallery=True)
    query = Images(args.pairs_csv)
    print(f"{len(gallery.ids)} gallery IDs and {len(query.ids)} pairs from {args.pairs_csv.name}")
    data = Comparisons(query, gallery, checkpoint["shortlist"], args.workers)
    results = evaluate(data, checkpoint, get_device())
    args.output_dir.mkdir(exist_ok=True, parents=True)
    output = args.output_dir / f"pill_v7_{args.pairs_csv.stem}_results.csv"
    results.to_csv(output, index=False)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
