"""Report field detection, exact number reads, and alignment coverage separately."""

import csv
import json
import shutil
from collections import Counter, defaultdict

from package_analysis.models.print_head import predict
from package_analysis.models.print_regions import discrepancy
from package_analysis.scripts.inspect_print import finish
from package_analysis.training.print_audit.annotations import OUT, WORK, catalog
from package_analysis.training.print_audit.train import load, subset, summarize


def report(rows, scores, model, attempts):
    summary = summarize(rows, scores, model["threshold"])
    group = defaultdict(list)
    numbers = defaultdict(Counter)
    actions = defaultdict(Counter)
    for row, p in zip(rows, scores):
        if row["case"] == "original":
            group[row["uid"]].append((row, p))
        if row["kind"] == "dosage":
            v = numbers[row["case"]]
            v["n"] += 1
            diff = discrepancy(row["read"], row["target"])
            v["readable"] += int(diff is not None and float(row["confidence"]) >= 0.7)
            v["exact"] += int(diff is False)
        if row["case"] == "altered":
            key = row["kind"] + "_" + row["action"]
            actions[key]["n"] += 1
            actions[key]["detected"] += int(p > model["threshold"])
    outcomes = Counter()
    specs = catalog()
    for item in attempts:
        pairs = group[item["uid"]]
        spec = specs[item["source"]][item["product"]]
        if pairs:
            observed, values = zip(*pairs)
            outcomes[finish({}, observed, values, model, spec)["result"]] += 1
        else:
            outcomes["Inconclusive"] += 1
    summary.update(
        photos=len(attempts),
        registered=sum(int(r["aligned"]) for r in attempts),
        original_decisions=outcomes,
        numeric_ocr=numbers,
        actions=actions,
    )
    return summary


def main():
    model = json.loads((OUT / "selected.json").read_text())
    rows, x = load()
    with (WORK / "alignments.csv").open() as stream:
        attempts = list(csv.DictReader(stream))
    summary = dict(iteration=model["iteration"], threshold=model["threshold"], splits={})
    shutil.copyfile(WORK / "alignments.csv", OUT / "alignments.csv")
    with (OUT / "scores.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        keys = [
            "uid",
            "product",
            "split",
            "kind",
            "case",
            "action",
            "expected",
            "target",
            "read",
            "confidence",
        ]
        writer.writerow([*keys, "anomaly_score", "review"])
        for split in ("val", "test", "external", "natural"):
            items, features = subset(rows, x, split)
            scores = predict(items, features, model)
            for r, p in zip(items, scores):
                r["confidence"] = float(r["confidence"])
                writer.writerow([*[r[k] for k in keys], float(p), int(p > model["threshold"])])
            stats = report(items, scores, model, [r for r in attempts if r["split"] == split])
            summary["splits"][split] = stats
            print(split, stats.get("balanced"), stats["original_decisions"], flush=True)
    (OUT / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
