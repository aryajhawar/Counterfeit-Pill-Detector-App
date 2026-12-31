"""Inspect an exact enrolled variant after product retrieval or entry of a claim."""

import argparse
import json
from pathlib import Path

import cv2
import torch

from package_analysis.models.pack_interior import RIM
from package_analysis.models.print_head import predict, status
from package_analysis.models.print_regions import discrepancy, extract
from package_analysis.models.print_text import read_line
from package_analysis.pipeline import read_photo
from package_analysis.training.pack_features import encoder
from package_analysis.training.print_audit.annotations import KINDS, OUT, catalog
from package_analysis.training.print_audit.features import features
from package_analysis.training.print_audit.registration import align


def align_claim(image, source, claim):
    available = catalog()[source]
    family = claim.split("-")[0]
    keys = [k for k in available if k.split("-")[0] == family]
    fits = {k: align(image, source, k) for k in keys}
    match, n = fits[claim]
    counts = {k: count if result is not None else 0 for k, (result, count) in fits.items()}
    best = max(counts, key=counts.get)
    other = best if best != claim and counts[best] >= max(20, 1.6 * counts[claim]) else None
    return match, counts, other


def finish(report, rows, scores, model, spec):
    fields = {}
    usable = []
    flagged = []
    for row, score in zip(rows, scores):
        kind = row["kind"]
        flag = bool(score > model["threshold"])
        detail = dict(score=float(score), review=flag)
        if flag:
            flagged.append(kind)
        if kind == "dosage":
            diff = discrepancy(row["read"], row["expected"])
            certain = row["confidence"] >= 0.70 and diff is not None
            detail.update(
                expected_number=row["expected"],
                unit_on_reference=spec["unit"],
                ocr_number=row["read"] or None,
                ocr_confidence=row["confidence"],
                comparison=("different" if diff else "same") if certain else "uncertain",
            )
            if certain and not diff:
                usable.append(kind)
        else:
            usable.append(kind)
        fields[kind] = detail
    for k in KINDS:
        if k not in fields:
            fields[k] = dict(reason="unreadable" if k in spec["regions"] else "no annotated region")
    report.update(result=status(usable, spec["regions"], flagged), fields=fields, flagged=flagged)
    return report


def inspect(image, claim, source="mobile", model=None, backbone=None, with_text=False):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    specs = catalog()[source]
    report = dict(claim=claim, source=source, authenticity="undetermined", result="Inconclusive")
    if claim not in specs:
        options = [k for k in specs if k.split("-")[0] == claim]
        return dict(report, reason="Exact reference required", available_variants=options)
    match, counts, other = align_claim(image, source, claim)
    report["landmarks"] = counts
    if other:
        return dict(
            report,
            result="Review",
            reason="Stronger alignment with another variant",
            alternative=other,
            flagged=["variant"],
        )
    if match is None:
        return dict(report, reason="Insufficient reference alignment")
    spec = specs[claim]
    rows, images = [], []
    report["image_size"] = [image.shape[1], image.shape[0]]
    report["regions_xy"] = {}
    for kind in spec["regions"]:
        pair = extract(match, source, claim, spec, kind)
        if pair is not None:
            ref, im, polygon = pair
            images.append((ref, im))
            report["regions_xy"][kind] = (polygon + RIM).round(1).tolist()
            if with_text and kind == "information":
                report["line_review"] = read_line(im, claim)
            rows.append(dict(kind=kind, expected=spec["number"] if kind == "dosage" else ""))
    if not rows:
        return dict(report, reason="No visible inspected regions")
    model = model or json.loads((OUT / "selected.json").read_text())
    x = features(rows, images, *(backbone or encoder()))
    report["review_threshold"] = model["threshold"]
    return finish(report, rows, predict(rows, x, model), model, spec)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--claim", required=True)
    parser.add_argument("--gallery", choices=["mobile", "pharmassist"], default="mobile")
    parser.add_argument(
        "--read-text",
        action="store_true",
        help="Also transcribe the stable information line for manual comparison",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            inspect(read_photo(args.image), args.claim, args.gallery, with_text=args.read_text),
            indent=2,
            allow_nan=False,
        )
    )
