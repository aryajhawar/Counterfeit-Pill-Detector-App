"""Evaluate on the same paired regions and track photo decision transitions separately."""

import csv
import json
from collections import Counter, defaultdict

from package_analysis.models.foil import flagged, predict
from package_analysis.models.print_regions import discrepancy
from package_analysis.scripts.inspect_recovery import finish, readout
from package_analysis.training.foil.evaluate import paired
from package_analysis.training.foil.train import summarize
from package_analysis.training.foil_recovery.data import OUT, PRIOR, REGIONS
from package_analysis.training.foil_recovery.train import dataset


def comparison(rows):
    def ids(data):
        return [(r["uid"], r["kind"], r["case"], r["action"], r["target"]) for r in data]

    with (PRIOR / "scores.csv").open() as f:
        if ids(rows) != ids([r for r in csv.DictReader(f) if r["split"] == rows[0]["split"]]):
            raise ValueError("Different benchmark")
    paired(rows)


def report(split, model, secondary):
    rows, x = dataset(split)
    comparison(rows)
    scores = predict(rows, x, model)
    metrics = summarize(rows, scores, model)
    details = []
    originals = defaultdict(list)
    numeric = defaultdict(Counter)
    specs = json.loads(REGIONS.read_text())
    for row, p in zip(rows, scores, strict=True):
        if row["case"] == "original":
            originals[row["uid"]].append((row, p))
        chosen = ""
        stable = False
        if row["kind"] == "dosage":
            chosen, stable = readout(row)
            count = numeric[row["case"]]
            count["n"] += 1
            count["exact"] += int(discrepancy(chosen, row["target"]) is False)
            count["stable_exact"] += int(stable and discrepancy(chosen, row["target"]) is False)
            count["stable_other"] += int(stable and discrepancy(chosen, row["target"]) is True)
        details.append(
            dict(
                row,
                score=float(p),
                review=int(flagged(row, p, model)),
                chosen=chosen,
                stable=int(stable),
            )
        )
    with (PRIOR / "photos.csv").open() as f:
        attempts = [r for r in csv.DictReader(f) if r["split"] == split]
    photos = []
    for r in attempts:
        uid = r["uid"]
        spec = specs[r["product"]]
        if uid in secondary:
            if int(r["aligned"]):
                raise ValueError("Primary decision was overridden")
            result = secondary[uid]
        else:
            entries = originals[uid]
            result = finish([a for a, b in entries], [b for a, b in entries], model, spec)
            result.update(
                route="primary" if int(r["aligned"]) else "none",
                reference=spec["uid"] if int(r["aligned"]) else "",
                inliers=r["inliers"],
            )
        dose = result["fields"].get("dosage", {})
        photos.append(
            dict(
                uid=uid,
                product=r["product"],
                split=split,
                previous=r["result"],
                route=result["route"],
                reference=result["reference"],
                inliers=result["inliers"],
                result=result["result"],
                flags=",".join(result["flagged"]),
                missing=",".join(result["missing"]),
                expected=spec["number"],
                template=result.get("alternate_number", spec["number"]),
                read=dose.get("read"),
                confirmed=dose.get("confirmed"),
            )
        )
    metrics.update(
        numeric=numeric,
        photos=len(photos),
        outcomes=Counter(r["result"] for r in photos),
        routes={
            k: Counter(r["result"] for r in photos if r["route"] == k)
            for k in ("primary", "alternate", "none")
        },
        transitions={
            k: Counter(r["result"] for r in photos if r["previous"] == k)
            for k in sorted(set(r["previous"] for r in photos))
        },
    )
    return metrics, details, photos


def main():
    model = json.loads((OUT / "selected.json").read_text())
    secondary = json.loads((OUT / "alternate.json").read_text())
    results = dict(iteration=model["iteration"])
    observations = []
    images = []
    for split in ("external", "holdout"):
        metrics, details, photos = report(split, model, secondary)
        results[split] = metrics
        print(
            split, metrics["standard"], metrics["outcomes"], metrics["routes"], metrics["numeric"]
        )
        observations.extend(details)
        images.extend(photos)
    for name, entries in (("scores", observations), ("photos", images)):
        with (OUT / (name + ".csv")).open("w") as f:
            writer = csv.DictWriter(
                f, list(dict.fromkeys(k for r in entries for k in r)), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(entries)
    (OUT / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
