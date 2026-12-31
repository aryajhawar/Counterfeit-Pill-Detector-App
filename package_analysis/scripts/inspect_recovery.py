"""Experimental print check with local deformation and alternate enrolled blisters."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from package_analysis.models.foil import decision, predict
from package_analysis.models.foil_digits import recover
from package_analysis.models.foil_motion import extra
from package_analysis.models.print_regions import discrepancy, extract
from package_analysis.pipeline import read_photo
from package_analysis.training.foil.features import features
from package_analysis.training.foil_recovery.data import OUT, REGIONS
from package_analysis.training.foil_recovery.gallery import match_alternate
from package_analysis.training.foil_recovery.train import enrich
from package_analysis.training.pack_features import encoder
from package_analysis.training.print_audit.registration import align


def readout(r):
    old = str(r["read"])
    first = float(r["confidence"])
    new = r["recovered"]
    second = float(r["support"])
    strong = second >= 0.20 and r["margin"] >= 0.15 and r["votes"] >= 3
    # Two confident, contradictory readings require manual inspection.
    if first >= 0.50 and strong and discrepancy(old, new):
        return "", False
    if first >= 0.50:
        return old, True
    return new, strong


def finish(rows, scores, model, spec):
    revised = []
    numeric = None
    for r in rows:
        item = dict(r)
        if r["kind"] == "dosage":
            value, stable = readout(r)
            # Pass a consensus indicator into the original decision routine.
            item.update(read=value, confidence=float(stable))
            numeric = r
        revised.append(item)
    result = decision(revised, scores, model, spec)
    if numeric:
        d = result["fields"]["dosage"]
        del d["vote_support"]
        d.update(
            original_read=numeric["read"],
            original_support=float(numeric["confidence"]),
            recovered_read=numeric["recovered"],
            support=numeric["support"],
            margin=numeric["margin"],
            votes=numeric["votes"],
        )
    return result


def compare(pairs, key, spec, model, backbone):
    rows = [dict(kind=k, expected=spec["number"] if k == "dosage" else "") for k in pairs]
    if not rows:
        return finish([], [], model, spec)
    images = list(pairs.values())
    x = features(rows, images, backbone)
    delta = np.stack([extra(a, b) for a, b in images])
    # Only primary fields have individually annotated OCR subwindows.
    digits = [(pairs["dosage"][1], key, len(spec["number"]))] if "dosage" in pairs else []
    ocr = recover(digits, backbone[1]) if digits else []
    rows, x = enrich(rows, x, delta, ocr)
    return finish(rows, predict(rows, x, model), model, spec)


def fallback(image, key, spec, model, backbone, hits=None):
    candidates = json.loads((OUT / "references.json").read_text()).get(key, {})
    if not candidates:
        return None
    match = match_alternate(image, key, candidates, hits)
    if match is None:
        return None
    idx, n, other, pairs = match
    result = compare(pairs, "", other, model, backbone)
    result.update(reference=other["uid"], inliers=n, route="alternate")
    if other["number"] != spec["number"]:
        result.update(
            result="Review",
            reason="Closer match to a different enrolled strength",
            primary_number=spec["number"],
            alternate_number=other["number"],
        )
        result["flagged"].append("variant")
    return result


def inspect(image, key):
    specs = json.loads(REGIONS.read_text())
    report = dict(claim=key, authenticity="undetermined", result="Inconclusive")
    if key not in specs:
        return dict(report, reason="Unknown product", available=sorted(specs))
    spec = specs[key]
    match, n = align(image, "foil", key)
    model = json.loads((OUT / "selected.json").read_text())
    backbone = encoder()
    if match is None:
        recovered = fallback(image, key, spec, model, backbone)
        if recovered:
            return dict(report, **recovered)
        return dict(report, reason="Insufficient alignment")
    pairs = {}
    for kind in spec["regions"]:
        part = extract(match, "foil", key, spec, kind)
        if part:
            pairs[kind] = part[:2]
    return dict(
        report,
        route="primary",
        inliers=n,
        reference=spec["uid"],
        **compare(pairs, key, spec, model, backbone),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--claim", required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    print(json.dumps(inspect(read_photo(args.image), args.claim), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
