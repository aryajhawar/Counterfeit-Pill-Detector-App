"""Compare fixed V7 and OCR-assisted V8 on exact catalog ID retrieval."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pill_recognition.models.pill_matcher_v8 import compare_text, combine
from pill_recognition.models.read_imprints_v8 import decode
from pill_recognition.training.v8_features import inputs
from pill_recognition.training.v7_features import ROOT, DATA


def rerank(order, candidates, scores):
    """Insert all scored IDs once, preserving the original order of the others."""
    head = np.take_along_axis(candidates, np.argsort(-scores, axis=1, kind="stable"), axis=1)
    tail = np.stack([row[~np.isin(row, chosen)] for row, chosen in zip(order, candidates)])
    return np.column_stack([head, tail])


def report(data, visual, query_maps, reference_maps, lookup, candidates, workers):
    text, turns = compare_text(query_maps, reference_maps, lookup, workers)
    base, _ = combine(visual, 0.)
    scores, swapped = combine(visual, text)
    if not np.isfinite(scores).all():
        raise ValueError("Invalid V8 scores")
    before = data.rerank(torch.from_numpy(base[:, :data.candidates.shape[1]]))
    after = rerank(data.order, candidates, scores)
    rows = []
    for i, best in enumerate(scores.argmax(1)):
        row = {"pilltype_id": data.query.ids[i],
               "front_path": data.query.paths[i, 0].relative_to(ROOT),
               "back_path": data.query.paths[i, 1].relative_to(ROOT)}
        row["v8_top5"] = "|".join(data.gallery.ids[after[i, :5]])
        row["v8_score_gap"] = float(np.diff(np.sort(scores[i])[-2:])[0])
        # The displayed strings describe the alignment chosen for the winner.
        # They are hypotheses, not labels or independent transcriptions.
        for side, name in enumerate(("front", "back")):
            b = 1 - side if swapped[i, best] else side
            turn = turns[i, best, side, b]
            ref = 2 * lookup[i, best] + b
            row[f"query_{name}_ocr"] = decode(query_maps[2*i + side, turn], .65)[0]
            row[f"matched_{name}_ocr"] = decode(reference_maps[ref], .65)[0]
        rows.append(row)
    results = pd.DataFrame(rows)
    for name, order in (("v7", before), ("v8", after)):
        ranks = data.ranks(order)
        results[name + "_rank"] = ranks
        results[name + "_prediction"] = data.gallery.ids[order[:, 0]]
        for k in (1, 5):
            hits = int((ranks <= k).sum())
            print(f"{name.upper()} Top-{k}: {100*hits/len(ranks):.2f}% ({hits}/{len(ranks)})")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gallery-csv", type=Path, default=DATA / "reference_gallery.csv")
    parser.add_argument("--pairs-csv", type=Path, default=DATA / "val_pairs.csv")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "evaluation")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    data, faces, refs, queries, lookup, candidates = inputs(args.pairs_csv, args.gallery_csv, args.workers)
    print(f"{len(data.gallery.ids)} gallery IDs, {args.pairs_csv.name}")
    results = report(data, faces, queries, refs, lookup, candidates, args.workers)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    output = args.output_dir / f"pill_v8_{args.pairs_csv.stem}_results.csv"
    results.to_csv(output, index=False)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
