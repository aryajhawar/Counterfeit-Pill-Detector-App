"""Inspect V12's predicted product for imprint-level anomalies on two photos."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from pill_recognition.models.imprint_anomaly import WIDTH
from pill_recognition.scripts import screen_anomaly
from pill_recognition.training.imprint_data import (
    BASE, MODEL, Images, comparisons, digest, gallery_data, setup,
)
from pill_recognition.training.pill_photos import prepare_pair
from pill_recognition.models.imprint_screen import predict


def load_model(path):
    params = json.loads(Path(path).read_text())
    if (params["version"] != "imprint_screen_v1" or
            params["base_sha256"] != digest(BASE/"selected.json")):
        raise ValueError("Incompatible imprint or pair screen weights")
    if not 0 < params["threshold"] < 1:
        raise ValueError("Invalid imprint threshold")
    return params


def screen(front, back, checkpoint=MODEL, workers=4, *, with_evidence=False):
    if workers < 1:
        raise ValueError("Need at least one worker")
    setup()
    model = load_model(checkpoint)
    base = screen_anomaly.load_model(BASE/"selected.json")
    with TemporaryDirectory() as folder:
        paths = prepare_pair(front, back, folder, set())
        first = screen_anomaly.score_pairs([paths], base, workers)[0]
        gallery = gallery_data()
        path = Path(folder)/"query.csv"
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["front_path","back_path","pilltype_id"])
            writer.writerow([*paths, gallery.ids[0]])
        query = Images(path)
        winners = np.full((2,1), first["identified_product"])
        ids, x = comparisons(query.paths.ravel(), query.embeddings[0], gallery, winners, workers)
        data = SimpleNamespace(rows=[dict(first, identified=first["identified_product"])],
                               ids=ids[None,:,:WIDTH], gallery=gallery.ids,
                               alt=x[None,:,:WIDTH], chosen=x[None,:,WIDTH:])
        rows, *_ = predict(data, model)
        row = rows[0]
        row.update(threshold=model["threshold"], ranking_gap=first["ranking_gap"],
                   flagged=bool(row["flagged"]), ambiguous_id=first["ambiguous_id"],
                   authenticity="undetermined", warning=first["warning"])
        if with_evidence:
            return row, data, model["heads"]
        return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--front", type=Path, required=True)
    parser.add_argument("--back", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=MODEL)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    try:
        print(json.dumps(screen(**vars(args)), indent=2, allow_nan=False))
    except (OSError, ValueError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
