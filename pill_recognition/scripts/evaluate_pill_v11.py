"""Evaluate a frozen V11 model against V10 with the full reference gallery."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pill_recognition.models.imprint_ocr_v8 import CharacterDetector
from pill_recognition.models.pill_matcher_v10 import rerank
from pill_recognition.models.pill_matcher_v11 import LookalikeMatcher
from pill_recognition.scripts.evaluate_pill_v10 import report
from pill_recognition.training.train_pill_v11 import fuse, predict_scores
from pill_recognition.training.v11_features import CHECKPOINT, DATA, ROOT, shortlist, density, evidence, upstream


def scored_candidates(csv_path, checkpoint=CHECKPOINT, workers=4):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if ck["depends"] != upstream():
        raise ValueError("Upstream weights differ from V11 training")
    model = LookalikeMatcher()
    model.load_state_dict(ck["model"])
    ocr = CharacterDetector().eval()
    ocr.load_state_dict(ck["reader"])
    data, head, base, v10 = shortlist(csv_path, workers)
    ids = head[:, :base.shape[1]]
    bias = density(data.gallery.embeddings, ids)
    features = evidence(data, ids, ocr, workers)
    final = fuse(base, v10, predict_scores(model, features), bias, **ck["mix"])
    return data, head, v10, final


def predict(csv_path, checkpoint=CHECKPOINT, workers=4):
    data, head, v10, final = scored_candidates(csv_path, checkpoint, workers)
    gap = np.diff(np.sort(final, axis=1)[:, -2:], axis=1).ravel()
    return data, rerank(head, v10), rerank(head, final), gap


def evaluate(predict_fn, checkpoint, previous, version, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--checkpoint", type=Path, default=checkpoint)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"evaluation")
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("Workers must be positive")
    path = DATA/f"{args.split}_pairs.csv"
    query = pd.read_csv(path)
    if query.empty:
        raise ValueError("Empty split")
    for earlier in (["train", "val"] if args.split == "test" else ["train"]):
        other = pd.read_csv(DATA/f"{earlier}_pairs.csv")
        if set(query.pilltype_id) & set(other.pilltype_id):
            raise ValueError("Consumer products overlap")
        if (set(query.front_path) | set(query.back_path)) & (set(other.front_path) | set(other.back_path)):
            raise ValueError("Consumer photos overlap")
    data, before, after, gap = predict_fn(path, args.checkpoint, args.workers)
    print(len(data.gallery.ids), "gallery IDs,", len(set(data.query.ids)), "query IDs,", path.name)
    rows = report(data, before, after, gap, previous=previous, version=version)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"pill_{version}_{args.split}_pairs_results.csv"
    rows.to_csv(output, index=False)
    print("Saved", output)


def main():
    evaluate(predict, CHECKPOINT, "v10", "v11", __doc__)


if __name__ == "__main__":
    main()
