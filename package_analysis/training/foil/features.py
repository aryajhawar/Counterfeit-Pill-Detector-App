"""Blister features and paired tests, with exact reuse of the prior external comparison."""

import csv
import json
from collections import Counter

import cv2
import numpy as np
import torch

from package_analysis.models.foil import batch_digits, normalized, stroke_features
from package_analysis.models.print_regions import extract, visual_pair
from package_analysis.training.foil.data import GROUPS, OUT, REGIONS, WORK
from package_analysis.training.pack_features import encoder
from package_analysis.training.print_audit.challenges import examples
from package_analysis.training.print_audit.features import cnn_pairs


def generate(row, specs):
    key = row["product"]
    spec = specs[key]
    with np.load(WORK / (row["uid"] + ".npz")) as f:
        result = f["warp"], f["support"], f["H"]
    split = row["split"]
    # 'test' uses a font family withheld from training and calibration.
    item = dict(row, source="foil", split="test" if split == "holdout" else split)
    for kind in spec["regions"]:
        pair = extract(result, "foil", key, spec, kind)
        if pair is None:
            continue
        ref, im, _ = pair
        meta = dict(
            uid=row["uid"],
            product=key,
            split=split,
            kind=kind,
            expected=spec["number"] if kind == "dosage" else "",
        )
        yield dict(meta, case="original", action="none", target=meta["expected"]), ref, im
        edits = examples(item, kind, ref, im, specs, GROUPS[split])
        if edits is None:
            continue
        control, change, action, number = edits
        yield dict(meta, case="control", action=action, target=meta["expected"]), ref, control
        yield dict(meta, case="altered", action=action, target=number or ""), ref, change
        if kind in ("logo", "information"):
            # Stress test: use camera pixels for the control and unchanged part of the edit.
            ctrl, alt, action, _ = examples(item, kind, im, im, specs, GROUPS[split])
            yield dict(meta, case="camera_control", action=action, target=""), ref, ctrl
            yield dict(meta, case="camera_altered", action=action, target=""), ref, alt


def features(rows, images, backbone):
    vectors = []
    digits = batch_digits(rows, images, backbone[1])
    for i, (row, (ref, im)) in enumerate(zip(rows, images, strict=True)):
        text, quality, custom = digits.get(i, ("", 0.0, [0.0] * 6))
        row.update(read=text, confidence=quality)
        vectors.append(custom + stroke_features(ref, im) + visual_pair(ref, im))
    norm = [(normalized(a), normalized(b)) for a, b in images]
    return np.column_stack(
        (np.float32(vectors), cnn_pairs(images, *backbone), cnn_pairs(norm, *backbone))
    )


def build():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    specs = json.loads(REGIONS.read_text())
    with (OUT / "alignments.csv").open() as f:
        records = list(csv.DictReader(f))
    backbone = encoder()
    for split in GROUPS:
        rows = []
        images = []
        for row in records:
            if row["split"] != split or not int(row["aligned"]):
                continue
            for meta, a, b in generate(row, specs):
                rows.append(meta)
                images.append((a, b))
        print(split, len(rows), Counter(r["kind"] for r in rows), flush=True)
        chunks = []
        for i in range(0, len(rows), 256):
            chunks.append(features(rows[i : i + 256], images[i : i + 256], backbone))
            print(split, i + len(chunks[-1]), flush=True)
        x = np.concatenate(chunks)
        if not np.isfinite(x).all():
            raise ValueError("Invalid features")
        np.save(WORK / (split + ".npy"), x)
        with (WORK / (split + ".csv")).open("w") as stream:
            writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    build()
