"""Paired comparison on all original Pharmassist queries, clustered by product."""

import csv
import json

import numpy as np

from package_analysis.training.generalization.data import REPORT
from package_analysis.training.pack_data import OUT


def predictions(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    by_id = {r["uid"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate query")
    return by_id


def paired(base, other):
    if base.keys() != other.keys() or any(
        r["product"] != other[uid]["product"] for uid, r in base.items()
    ):
        raise ValueError("Changed evaluation queries or labels")

    def hits(source):
        return np.array([source[k]["predicted"] == base[k]["product"] for k in base], int)

    before, after = hits(base), hits(other)
    labels = np.array([r["product"] for r in base.values()])
    products = np.unique(labels)
    groups = [labels == k for k in products]
    if len({g.sum() for g in groups}) != 1:
        raise ValueError("Expected equal numbers per product")
    rng = np.random.default_rng(2026)
    delta = after - before
    per_class = np.array([delta[mask].mean() for mask in groups])
    samples = rng.choice(per_class, (10000, len(products)), replace=True).mean(1)
    return dict(
        queries=len(base),
        products=len(products),
        fixed=int((delta == 1).sum()),
        lost=int((delta == -1).sum()),
        both_wrong=int(((before + after) == 0).sum()),
        top1_change=float(delta.mean()),
        product_bootstrap_95=np.quantile(samples, [0.025, 0.975]).tolist(),
        classes_with_all_correct=int(sum(after[g].all() for g in groups)),
    )


def main():
    base = predictions(OUT / "external_predictions.csv")
    variants = {
        k: predictions(REPORT / (k + "_predictions.csv")) for k in ("pharmassist", "expanded")
    }
    report = {k: paired(base, v) for k, v in variants.items()}
    print(report)
    (REPORT / "paired.json").write_text(json.dumps(report, indent=2) + "\n")
    with (REPORT / "per_product.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["product", "queries", "v1_correct", "v2_correct", "expanded_correct"])
        for label in sorted({r["product"] for r in base.values()}):
            keys = [k for k, r in base.items() if r["product"] == label]
            writer.writerow(
                [
                    label,
                    len(keys),
                    *[
                        sum(d[k]["predicted"] == label for k in keys)
                        for d in (base, *variants.values())
                    ],
                ]
            )


if __name__ == "__main__":
    main()
