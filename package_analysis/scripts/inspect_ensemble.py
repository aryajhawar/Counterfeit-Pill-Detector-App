"""Inspect an enrolled blister using the frozen validation-selected ensemble."""

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch

from package_analysis.models.foil import predict
from package_analysis.models.foil_consensus import attach, finish
from package_analysis.models.foil_digits import recover
from package_analysis.models.foil_ensemble import blend, members
from package_analysis.models.foil_evidence import details, read_ink
from package_analysis.models.foil_motion import extra
from package_analysis.models.print_regions import extract
from package_analysis.training.foil.features import features
from package_analysis.training.foil_ensemble.data import OUT, RECOVERY
from package_analysis.training.foil_ensemble.vision import recognize
from package_analysis.training.foil_recovery.data import REGIONS
from package_analysis.training.foil_recovery.gallery import match_alternate
from package_analysis.training.foil_recovery.train import enrich
from package_analysis.training.pack_features import encoder
from package_analysis.training.print_audit.registration import align


def compare(pairs, key, spec, model, backbone, variant):
    rows = [dict(kind=k, expected=spec["number"] if k == "dosage" else "") for k in pairs]
    if not rows:
        return finish([], [], model, spec, variant)
    images = list(pairs.values())
    x = features(rows, images, backbone)
    delta = np.stack([extra(a, b) for a, b in images])
    digits = [(pairs["dosage"][1], key, len(spec["number"]))] if "dosage" in pairs else []
    ocr = recover(digits, backbone[1]) if digits else []
    rows, x = enrich(rows, x, delta, ocr)
    used = {idx for h in model["heads"].values() for idx in h["indices"]}
    if used.intersection({2, 3}):
        x = np.column_stack(
            [
                x,
                np.stack(
                    [details(a, b, r["kind"]) for r, (a, b) in zip(rows, images, strict=True)]
                ),
            ]
        )
    scores = np.zeros((len(rows), 4))
    for i in used:
        scores[:, i] = predict(rows, x, members()[i])
    p = blend(rows, scores, model)
    vision_ok = True
    if digits:
        ink = read_ink(digits, backbone[1])
        try:
            vision = recognize(digits)
        except (OSError, ValueError, subprocess.SubprocessError):
            vision_ok = False
            vision = [[]]
        attach(rows, ink, vision)
    result = finish(rows, p, model, spec, variant)
    if not vision_ok:
        result["warning"] = (
            "Vision OCR unavailable. Full strength confirmation requires the local Swift reader."
        )
        result["fields"]["dosage"]["confirmed"] = False
        if result["result"] != "Review":
            result["result"] = "Inconclusive"
    return result


def inspect(image, key, backbone=None):
    specs = json.loads(REGIONS.read_text())
    report = dict(claim=key, authenticity="undetermined", result="Inconclusive")
    if key not in specs:
        return dict(report, reason="Unknown product", available=sorted(specs))
    spec = specs[key]
    model = json.loads((OUT / "selected.json").read_text())
    match, n = align(image, "foil", key)
    if match is not None:
        pairs = {}
        for kind in spec["regions"]:
            part = extract(match, "foil", key, spec, kind)
            if part:
                pairs[kind] = part[:2]
        active = spec
        route = "primary"
    else:
        candidates = json.loads((RECOVERY / "references.json").read_text()).get(key, {})
        fallback = match_alternate(image, key, candidates) if candidates else None
        if fallback is None:
            return dict(report, reason="Insufficient alignment")
        _, n, active, pairs = fallback
        route = "alternate"
    variant = spec["number"] != active["number"]
    if variant:
        report.update(primary_number=spec["number"], alternate_number=active["number"])
    result = compare(
        pairs, key if route == "primary" else "", active, model, backbone or encoder(), variant
    )
    return dict(report, route=route, reference=active["uid"], inliers=n, **result)


def main():
    from package_analysis.pipeline import read_photo

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--claim", required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    print(json.dumps(inspect(read_photo(args.image), args.claim), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
