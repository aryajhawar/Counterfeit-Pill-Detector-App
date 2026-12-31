"""Run the unchanged mobile-trained print head on the additional five-product test."""

import csv
import json
from collections import Counter, defaultdict

import cv2
import numpy as np
import torch

from package_analysis.models.print_head import predict
from package_analysis.scripts.inspect_print import finish
from package_analysis.training.foil.data import OUT, REGIONS
from package_analysis.training.foil.features import generate
from package_analysis.training.pack_features import encoder
from package_analysis.training.print_audit.features import features
from package_analysis.training.print_audit.train import summarize


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with (OUT / "alignments.csv").open() as f:
        attempts = [r for r in csv.DictReader(f) if r["split"] == "holdout"]
    specs = json.loads(REGIONS.read_text())
    model = json.loads((OUT.parent / "print_audit/selected.json").read_text())
    rows = []
    images = []
    for item in attempts:
        if int(item["aligned"]):
            for row, ref, im in generate(item, specs):
                if not row["case"].startswith("camera_"):
                    rows.append(row)
                    images.append((ref, im))

    def keys(r):
        return tuple(r[k] for k in ("uid", "kind", "case", "action", "target"))

    with (OUT / "scores.csv").open() as f:
        if [keys(r) for r in rows] != [
            keys(r)
            for r in csv.DictReader(f)
            if r["split"] == "holdout" and not r["case"].startswith("camera_")
        ]:
            raise ValueError("Pair mismatch")
    net = encoder()
    chunks = []
    for i in range(0, len(rows), 240):
        chunks.append(features(rows[i : i + 240], images[i : i + 240], *net))
    scores = predict(rows, np.concatenate(chunks), model)
    report = summarize(rows, scores, model["threshold"])
    original = defaultdict(list)
    for row, s in zip(rows, scores, strict=True):
        if row["case"] == "original":
            original[row["uid"]].append((row, s))
    outcomes = Counter()
    for r in attempts:
        items = original[r["uid"]]
        if items:
            fields, values = zip(*items)
            outcomes[finish({}, fields, values, model, specs[r["product"]])["result"]] += 1
        else:
            outcomes["Inconclusive"] += 1
    report["outcomes"] = outcomes
    print(report)
    (OUT / "holdout_baseline.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
