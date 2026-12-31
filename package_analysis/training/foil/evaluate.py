"""Evaluate a frozen model, including missed coverage, on two test partitions."""

import csv
import json
from collections import Counter, defaultdict

import cv2
import numpy as np

from package_analysis.models.foil import decision, flagged, predict
from package_analysis.models.print_regions import discrepancy
from package_analysis.scripts.audit_enrollment import phash
from package_analysis.training.foil.data import CACHE, OUT, REGIONS
from package_analysis.training.foil.train import load, summarize


def check_comparison(rows):
    with (OUT.parent / "print_audit/scores.csv").open() as stream:
        previous = [r for r in csv.DictReader(stream) if r["split"] == "external"]

    def keys(items):
        return Counter((r["uid"], r["kind"], r["case"], r["action"], r["target"]) for r in items)

    if keys(previous) != keys([r for r in rows if not r["case"].startswith("camera_")]):
        raise ValueError("Prior benchmark patches changed")
    return {r["uid"] for r in previous if r["case"] == "original" and int(r["review"])}


def distance(row, spec):
    def bits(base, uid):
        return phash(cv2.imread(str(base / (uid + ".jpg")), 0))

    anchor = bits(CACHE / "pharmassist", spec["uid"])
    base = CACHE / "v2" if row["source"] == "extra" else CACHE
    return int((anchor != bits(base / row["source"], row["uid"])).sum())


def paired(rows):
    controls = Counter(
        (r["uid"], r["kind"], r["action"], r["case"].replace("control", "altered"))
        for r in rows
        if r["case"].endswith("control")
    )
    changes = Counter(
        (r["uid"], r["kind"], r["action"], r["case"]) for r in rows if r["case"].endswith("altered")
    )
    if controls != changes or any(v != 1 for v in controls.values()):
        raise ValueError("Broken or duplicate challenge pairs")


def report(split, model, specs, attempts):
    rows, x = load(split)
    paired(rows)
    previous = check_comparison(rows) if split == "external" else None
    scores = predict(rows, x, model)
    metrics = summarize(rows, scores, model)
    grouped = defaultdict(list)
    readings = defaultdict(Counter)
    details = []
    for row, p in zip(rows, scores, strict=True):
        if row["case"] == "original":
            grouped[row["uid"]].append((row, p))
        if row["kind"] == "dosage":
            count = readings[row["case"]]
            count["n"] += 1
            count["exact"] += int(discrepancy(row["read"], row["target"]) is False)
        details.append(dict(row, score=float(p), review=int(flagged(row, p, model))))
    photos = []
    for item in attempts:
        uid = item["uid"]
        k = item["product"]
        entries = grouped[uid]
        result = decision([r for r, _ in entries], [s for _, s in entries], model, specs[k])
        photos.append(
            dict(
                item,
                result=result["result"],
                flags=",".join(result["flagged"]),
                unavailable=",".join(result["missing"]),
                reference_phash_distance=distance(item, specs[k]),
            )
        )
    metrics.update(
        attempts=len(photos),
        aligned=sum(int(r["aligned"]) for r in photos),
        outcomes=Counter(r["result"] for r in photos),
        numeric_ocr=readings,
    )
    if previous is not None:
        now = {r["uid"] for r in photos if r["result"] == "Review"}
        metrics["review_comparison"] = dict(
            resolved=len(previous - now), new=len(now - previous), repeated=len(now & previous)
        )
    far = {r["uid"] for r in photos if r["reference_phash_distance"] > 8}
    keep = [i for i, r in enumerate(rows) if r["uid"] in far]
    metrics["excluding_near_duplicates"] = dict(
        attempts=len(far), **summarize([rows[i] for i in keep], scores[keep], model)
    )
    products = defaultdict(Counter)
    for r in photos:
        products[r["product"]][r["result"]] += 1
    for r in details:
        if r["case"] in {"altered", "control"}:
            product = products[r["product"]]
            product["trials"] += 1
            product["correct"] += int(r["review"] == (r["case"] == "altered"))
    metrics["products"] = products
    metrics["mean_product_accuracy"] = float(
        np.mean([c["correct"] / c["trials"] for c in products.values() if c["trials"]])
    )
    return metrics, details, photos


def main():
    specs = json.loads(REGIONS.read_text())
    model = json.loads((OUT / "selected.json").read_text())
    with (OUT / "alignments.csv").open() as f:
        attempts = list(csv.DictReader(f))
    results = dict(iteration=model["iteration"])
    cases = []
    photos = []
    for split in ["external", "holdout"]:
        metrics, details, images = report(
            split, model, specs, [r for r in attempts if r["split"] == split]
        )
        results[split] = metrics
        cases.extend(details)
        photos.extend(images)
        print(
            split,
            metrics["standard"],
            metrics["camera"],
            metrics["outcomes"],
            metrics["numeric_ocr"],
        )
    for name, rows in (("scores", cases), ("photos", photos)):
        with (OUT / (name + ".csv")).open("w") as f:
            writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    (OUT / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
