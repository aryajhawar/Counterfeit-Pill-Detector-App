"""Research CLI for the frozen border-trimmed packaging model."""

import argparse
import json
from pathlib import Path

import numpy as np

from package_analysis.models.pack_interior import interior
from package_analysis.pipeline import read_photo
from package_analysis.reference_matching import assess
from package_analysis.training.generalization.data import REPORT, rows_for
from package_analysis.training.generalization.features import Extractor
from package_analysis.training.generalization.train import Enrolled


def verify(image, claim, source="pharmassist", expanded=False):
    if expanded and source != "pharmassist":
        raise ValueError("Expanded enrollment is specific to Pharmassist")
    refs = [r for r in rows_for(source) if r["role"] == "ref"]
    if expanded:
        refs += rows_for("extra")
    result = dict(claim=claim, source=source, references=len(refs), authenticity="undetermined")
    if claim not in {r["product"] for r in refs}:
        return dict(result, result="Inconclusive", reason="Unenrolled product")
    if interior(image).astype(np.float32).std(axis=(0, 1)).max() < 2:
        return dict(result, result="Inconclusive", reason="Insufficient contrast")
    with np.load(REPORT / "selected.npz") as f:
        model = dict(f)
    gallery = Enrolled(refs)
    x, points, _ = Extractor().batch([image])
    local = gallery.compare(x, points)
    scores, neural, geo = gallery.predict(x, local, model)
    idx = list(gallery.products).index(claim)
    threshold = float(model["threshold"])
    score = float(scores[0, idx])
    top = gallery.products[np.argsort(-scores[0])[:5]].tolist()
    return dict(
        result,
        result=assess(score, threshold),
        score=score,
        threshold=threshold,
        closest=top[0],
        top_five=top,
        neural=float(neural[0, idx]),
        artwork=float(geo[0, idx]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--claim", required=True)
    parser.add_argument("--gallery", choices=["mobile", "pharmassist"], default="pharmassist")
    parser.add_argument("--expanded", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            verify(read_photo(args.image), args.claim, args.gallery, args.expanded),
            indent=2,
            allow_nan=False,
        )
    )
