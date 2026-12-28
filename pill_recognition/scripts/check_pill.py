"""Compare two preprocessed pill photos to a claimed ePillID product."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from PIL import Image

from pill_recognition.scripts.evaluate_claim_check import predict
from pill_recognition.training.train_claim_check import CHECKPOINT
from pill_recognition.training.v7_features import DATA


def check(front, back, claim, workers=3, v10=False, v11=False, v12=False):
    gallery = pd.read_csv(DATA/"reference_gallery.csv", dtype=str)
    if claim not in set(gallery.pilltype_id):
        return {"result": "inconclusive", "reason": "Unknown catalog ID"}
    pictures = []
    for path in (front, back):
        with Image.open(path) as image:
            if image.size != (224, 224):
                raise ValueError("Use centered, black-padded 224 by 224 pill crops")
            pictures.append(image.convert("RGB").tobytes())
    if pictures[0] == pictures[1]:
        raise ValueError("Two different face photographs are required")
    with TemporaryDirectory() as folder:
        csv_path = Path(folder)/"query.csv"
        # The dataset loader expects a catalog ID. In inference the shortlist
        # comes from the photographs alone, with no target insertion.
        with csv_path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["front_path", "back_path", "pilltype_id"])
            writer.writerow([front.resolve(), back.resolve(), claim])
        if v12:
            from pill_recognition.scripts.evaluate_pill_v12 import predict as predict_v12
            data, _, head, margin = predict_v12(csv_path, workers=workers)
        elif v11:
            from pill_recognition.scripts.evaluate_pill_v11 import predict as predict_v11
            data, _, head, margin = predict_v11(csv_path, workers=workers)
        elif v10:
            from pill_recognition.scripts.evaluate_pill_v10 import predict as predict_v10
            data, _, head, margin = predict_v10(csv_path, workers=workers)
        else:
            data, head, margin, _, _ = predict(csv_path, CHECKPOINT, workers)
    ids = data.gallery.ids[head[0, :2]].tolist()
    return {"result": "visual match" if ids[0] == claim else "visual mismatch",
            "claim": claim, "top_two_ids": ids, "ranking_margin": abs(float(margin[0])),
            "limitation": "Research output only. Authenticity and safety are undetermined."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--front", required=True, type=Path)
    parser.add_argument("--back", required=True, type=Path)
    parser.add_argument("--claim", required=True)
    version = parser.add_mutually_exclusive_group()
    version.add_argument("--v10", action="store_true", help="Rescore six candidates with both imprint readers")
    version.add_argument("--v11", action="store_true", help="Use the V11 lookalike comparator")
    version.add_argument("--v12", action="store_true", help="Use V12 print, color and local geometry")
    args = parser.parse_args()
    print(json.dumps(check(args.front, args.back, args.claim, v10=args.v10, v11=args.v11, v12=args.v12), indent=2))


if __name__ == "__main__":
    main()
