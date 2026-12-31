"""Research-only blister print inspection for a specified reference product."""

import argparse
import json
from pathlib import Path

import cv2
import torch

from package_analysis.models.foil import decision, predict
from package_analysis.models.print_regions import extract
from package_analysis.pipeline import read_photo
from package_analysis.training.foil.data import OUT, REGIONS
from package_analysis.training.foil.features import features
from package_analysis.training.pack_features import encoder
from package_analysis.training.print_audit.registration import align


def inspect(image, claim, backbone=None, model=None):
    specs = json.loads(REGIONS.read_text())
    report = dict(claim=claim, authenticity="undetermined", result="Inconclusive")
    if claim not in specs:
        return dict(report, reason="Unknown blister template", available=sorted(specs))
    spec = specs[claim]
    match, n = align(image, "foil", claim)
    report["inliers"] = n
    if match is None:
        return dict(report, reason="Insufficient print alignment")
    rows = []
    images = []
    for kind in spec["regions"]:
        pair = extract(match, "foil", claim, spec, kind)
        if pair is None:
            continue
        rows.append(dict(kind=kind, expected=spec["number"] if kind == "dosage" else ""))
        images.append(pair[:2])
    if not rows:
        return dict(report, reason="No visible annotated fields")
    model = model or json.loads((OUT / "selected.json").read_text())
    x = features(rows, images, backbone or encoder())
    scores = predict(rows, x, model)
    report.update(decision(rows, scores, model, spec))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claim", required=True)
    parser.add_argument("--image", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    print(json.dumps(inspect(read_photo(args.image), args.claim), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
