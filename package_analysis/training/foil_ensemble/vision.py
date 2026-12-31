"""Optional independent number reader for ambiguous strengths, running entirely locally."""

import base64
import json
import subprocess

import cv2
import numpy as np

from package_analysis.models.foil_evidence import ink_views
from package_analysis.models.print_regions import digit_image, discrepancy
from package_analysis.training.foil_ensemble.data import WORK, patches


def panel(image, key, length):
    tiles = list(ink_views(image, key, length))
    page = np.full((4 * 124, 416), 255, np.uint8)
    for j, tile in enumerate([digit_image(image), tiles[0], tiles[3], tiles[5]]):
        width = min(384, int(tile.shape[1] * 1.65))
        x = (page.shape[1] - width) // 2
        page[124 * j + 14 : 124 * j + 110, x : x + width] = cv2.resize(
            tile, (width, 96), interpolation=cv2.INTER_CUBIC
        )
    return base64.b64encode(cv2.imencode(".png", page)[1]).decode()


def votes(items):
    # Multiple text fragments on one row are not independent readings.
    lines = {}
    for item in items:
        i = int(item["y"] * 4)
        value = item["text"].strip().replace(",", ".")
        if discrepancy(value, "0") is None:
            continue
        if i in lines:
            lines[i] = None
        else:
            lines[i] = (value, item["confidence"])
    return [v for v in lines.values() if v]


def recognize(samples):
    binary = WORK / "read_digits"
    if not binary.exists():
        raise FileNotFoundError("Compile read_digits.swift before caching Vision results")
    if not samples:
        return []
    result = subprocess.run(
        [str(binary)],
        input="".join(panel(*item) + "\n" for item in samples),
        text=True,
        capture_output=True,
        timeout=90 + 2 * len(samples),
        check=True,
    )
    readings = [votes(json.loads(line)) for line in result.stdout.splitlines()]
    if len(readings) != len(samples):
        raise ValueError("Incorrect Vision result count")
    return readings


def main():
    cv2.setNumThreads(1)
    for split in ("val", "external", "holdout", "alternate"):
        samples = [
            (im, meta["product"] if split != "alternate" else "", len(meta["expected"]))
            for meta, _, im in patches(split)
            if meta["kind"] == "dosage"
        ]
        values = recognize(samples)
        (WORK / (split + "_vision.json")).write_text(json.dumps(values))
        print(split, len(values), sum(bool(v) for v in values), flush=True)


if __name__ == "__main__":
    main()
