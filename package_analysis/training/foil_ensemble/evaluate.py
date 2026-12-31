"""Evaluate frozen calibrated scores, fallback coverage and original photo transitions."""

import csv
import json
from collections import Counter, defaultdict

from package_analysis.models.foil import flagged
from package_analysis.models.foil_consensus import finish, resolve
from package_analysis.models.foil_ensemble import blend
from package_analysis.models.print_regions import discrepancy
from package_analysis.training.foil.train import summarize
from package_analysis.training.foil_ensemble.data import OUT, RECOVERY
from package_analysis.training.foil_ensemble.train import diagnostics, read_data
from package_analysis.training.foil_recovery.data import PRIOR, REGIONS
from package_analysis.training.foil_recovery.evaluate import comparison


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def metrics(split, model, details, groups):
    rows, raw = read_data(split)
    p = blend(rows, raw, model)
    stats = {}
    if split != "alternate":
        comparison(rows)
        stats = summarize(rows, p, model)
        stats["calibration"] = {
            k: diagnostics(rows, s)
            for k, s in (
                ("foil", raw[:, 0]),
                ("recovery", raw[:, 1]),
                ("mean", raw[:, :2].mean(1)),
                ("ensemble", p),
            )
        }
    numbers = defaultdict(Counter)
    for r, m, s in zip(rows, raw, p, strict=True):
        if r["case"] == "original":
            groups[r["uid"]].append((r, s))
        text = ""
        stable = False
        evidence = ""
        if r["kind"] == "dosage":
            text, stable, evidence = resolve(r)
            count = numbers[r["case"]]
            count["n"] += 1
            if stable:
                key = (
                    "match"
                    if discrepancy(text, r.get("target", r["expected"])) is False
                    else "other"
                )
                count[key] += 1
            else:
                count["uncertain"] += 1
        details.append(
            dict(
                uid=r["uid"],
                product=r["product"],
                split=r["split"],
                route="alternate" if split == "alternate" else "primary",
                kind=r["kind"],
                case=r["case"],
                action=r.get("action", "none"),
                target=r.get("target", r["expected"]),
                foil=m[0],
                recovery=m[1],
                local=m[2],
                combined=m[3],
                score=float(s),
                review=int(flagged(r, s, model)),
                text=text,
                stable=int(stable),
                evidence=evidence,
            )
        )
    stats["numeric"] = numbers
    return stats


def photo_report(model, stats, groups):
    references = json.loads(REGIONS.read_text())
    secondary = {
        s["uid"]: s
        for specs in json.loads((RECOVERY / "references.json").read_text()).values()
        for s in specs.values()
    }
    prior = {r["uid"]: r["result"] for r in table(PRIOR / "photos.csv")}
    photos = []
    for r in table(RECOVERY / "photos.csv"):
        uid = r["uid"]
        primary = references[r["product"]]
        spec = secondary[r["reference"]] if r["route"] == "alternate" else primary
        variant = spec["number"] != primary["number"]
        entries = groups.get(uid, [])
        report = finish([a for a, s in entries], [s for a, s in entries], model, spec, variant)
        dose = report["fields"].get("dosage", {})
        photos.append(
            dict(
                uid=uid,
                product=r["product"],
                split=r["split"],
                route=r["route"],
                reference=r["reference"],
                foil=prior[uid],
                recovery=r["result"],
                result=report["result"],
                flags=",".join(report["flagged"]),
                missing=",".join(report["missing"]),
                expected=primary["number"],
                template=spec["number"],
                number=dose.get("read"),
                confirmed=dose.get("confirmed"),
            )
        )
    for split in ("external", "holdout"):
        items = [r for r in photos if r["split"] == split]
        stats[split]["photos"] = len(items)
        stats[split]["outcomes"] = {
            k: Counter(r[k] for r in items) for k in ("foil", "recovery", "result")
        }
        for group in ("route", "recovery"):
            stats[split][group] = {
                g: Counter(r["result"] for r in items if r[group] == g)
                for g in sorted({r[group] for r in items})
            }
    return photos


def main():
    model = json.loads((OUT / "selected.json").read_text())
    details = []
    groups = defaultdict(list)
    stats = dict(iteration=model["iteration"])
    for split in ("external", "holdout", "alternate"):
        stats[split] = metrics(split, model, details, groups)
    photos = photo_report(model, stats, groups)
    for split in ("external", "holdout"):
        v = stats[split]
        print(split, v["standard"], v["camera"], v["outcomes"], v["numeric"])
    for name, rows in (("scores", details), ("photos", photos)):
        with (OUT / (name + ".csv")).open("w") as f:
            writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    (OUT / "results.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
