"""Derive score scales from matched validation controls only."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PILL = ROOT / "pill_recognition/evaluation/screening/imprint_anomaly"
PACK = ROOT / "package_analysis/evaluation/generalization"
SCALES = HERE / "evaluation/scales.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validation():
    import numpy as np

    from package_analysis.training.generalization.train import Enrolled, partition, read

    with (PILL / "val.csv").open() as f:
        pill = [float(r["anomaly_score"]) for r in csv.DictReader(f) if r["condition"] == "matched"]
    pill_path = PILL / "selected.json"
    pack_path = PACK / "selected.npz"
    with np.load(pack_path, allow_pickle=False) as saved:
        model = dict(saved)
    queries, refs = partition("mobile", "val")
    gallery = Enrolled(refs)
    x, points = read(queries)
    scores = gallery.predict(x, gallery.compare(x, points), model)[0]
    pack = [
        float(s[list(gallery.products).index(row["product"])])
        for row, s in zip(queries, scores, strict=True)
    ]
    return {
        "pill": dict(
            source="imprint/val/matched",
            n=len(pill),
            median=median(pill),
            threshold=json.loads(pill_path.read_text())["threshold"],
            sha256=digest(pill_path),
        ),
        "package": dict(
            source="mobile/val/clean",
            n=len(pack),
            median=median(pack),
            threshold=float(model["threshold"]),
            sha256=digest(pack_path),
        ),
    }


if __name__ == "__main__":
    SCALES.write_text(json.dumps(validation(), indent=2, allow_nan=False) + "\n")
    print(SCALES.read_text())
