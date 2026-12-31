"""Resolve a printed number independently from the reference, then compare."""

from collections import defaultdict
from decimal import Decimal

from package_analysis.models.foil import decision
from package_analysis.models.print_regions import discrepancy
from package_analysis.scripts.inspect_recovery import readout


def attach(rows, ink, vision):
    paired = iter(zip(ink, vision, strict=True))
    for row in rows:
        if row["kind"] == "dosage":
            row["ink"], row["vision"] = next(paired)
    if next(paired, None) is not None:
        raise ValueError("Unexpected numeric rows")


def resolve(r):
    # Each family has at most one vote per candidate. Never supply the expected number.
    weak = defaultdict(set)
    strong = set()

    def add(text, name, confident):
        if discrepancy(text, "0") is None:
            return
        k = format(Decimal(text), "f")
        weak[k].add(name)
        if confident:
            strong.add(k)

    prior, stable = readout(r)
    if float(r["confidence"]) >= 0.5 and not stable:
        return "", False, "conflicting prior readings"
    if stable:
        add(prior, "prior", True)
    elif r["margin"] >= 0.055 and r["votes"] >= 2:
        add(r["recovered"], "prior", False)
    text, support, margin, n = r["ink"]
    if margin >= 0.08 and n >= 2:
        add(text, "ink", support >= 0.38 and margin >= 0.25 and n >= 4)
    groups = defaultdict(list)
    for value, conf in r["vision"]:
        if conf >= 0.45 and discrepancy(value, "0") is not None:
            groups[format(Decimal(value), "f")].append(conf)
    for value, conf in groups.items():
        add(value, "vision", len(conf) >= 2 and sum(conf) >= 1.5)
    supported = strong | {k for k, v in weak.items() if len(v) >= 2}
    if len(supported) != 1:
        return "", False, "conflict" if supported else "insufficient agreement"
    value = next(iter(supported))
    return value, True, "+".join(sorted(weak[value]))


def finish(rows, scores, model, spec, variant=False):
    revised = []
    numeric = None
    for r in rows:
        item = dict(r)
        if r["kind"] == "dosage":
            value, ok, reason = resolve(r)
            item.update(read=value, confidence=float(ok))
            numeric = r
        revised.append(item)
    report = decision(revised, scores, model, spec)
    if numeric is not None:
        field = report["fields"]["dosage"]
        del field["vote_support"]
        field.update(
            consensus=reason,
            baseline=numeric["read"],
            recovered=numeric["recovered"],
            ink=numeric["ink"][0],
            vision=[v for v, c in numeric["vision"]],
        )
    if variant:
        report.update(
            result="Review", reason="Alternate reference has a different labeled strength"
        )
        report["flagged"].append("variant")
    return report
