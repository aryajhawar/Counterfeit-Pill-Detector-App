"""Summarize fixed predictions without changing trial selection or thresholds."""

import json
from collections import defaultdict

import numpy as np

from pill_recognition.scripts.prepare_mixed_view import read_rows
from pill_recognition.training.product_data import OUT
from pill_recognition.training.train_anomaly import save_json


def cluster_difference(rows, mode):
    """Matched false-flag change. Resample front product IDs, preserving pairs."""
    groups = defaultdict(list)
    for r in rows:
        if r["condition"] == "matched":
            groups[r["front_product"]].append(int(r[mode]) - int(r["imprint"]))
    changes = np.array([sum(x) for x in groups.values()])
    counts = np.array([len(x) for x in groups.values()])
    ids = np.random.default_rng(913).integers(len(groups), size=(10000, len(groups)))
    diff = changes[ids].sum(1) / counts[ids].sum(1)
    return dict(
        products=len(groups),
        change=float(changes.sum() / counts.sum()),
        percentile_95=np.quantile(diff, [0.025, 0.975]).tolist(),
    )


def count(rows):
    pos = [r for r in rows if r["label"] == "counterfeit"]
    neg = [r for r in rows if r["label"] in {"authentic", "agency_authentic", "presumed_authentic"}]
    if len(rows) != len(pos) + len(neg):
        raise ValueError("Unexpected evidence in the scored subset")
    return dict(
        counterfeits=len(pos),
        detected=sum(int(r["flagged"]) for r in pos),
        controls=len(neg),
        false_flags=sum(int(r["flagged"]) for r in neg),
        presumed=sum(r["label"] == "presumed_authentic" for r in neg),
    )


def summarize():
    rows = read_rows(OUT / "external.csv")
    scored = [r for r in rows if r["status"] == "scored"]
    catalog = read_rows(OUT / "test.csv")
    report = dict(
        inventory=len(rows),
        scored=len(scored),
        external=count(scored),
        by_source={
            src: count([r for r in scored if r["source"] == src])
            for src in sorted({r["source"] for r in scored})
        },
        matched_false_flag_change_vs_imprint={
            k: cluster_difference(catalog, k) for k in ("automatic", "supplied", "single")
        },
    )
    save_json(OUT / "audit.json", report)
    return report


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
