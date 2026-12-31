"""Regression checks for the print verifier without downloads."""

import csv
import json
import unittest
from collections import Counter

import numpy as np

from package_analysis.models.print_head import status
from package_analysis.models.print_regions import discrepancy, feature_row
from package_analysis.models.print_text import line_result
from package_analysis.scripts.inspect_print import inspect
from package_analysis.training.pack_data import OUT as V1
from package_analysis.training.print_audit.annotations import (
    CATALOG,
    KINDS,
    OUT,
    catalog,
)
from package_analysis.training.print_audit.challenges import changed_number
from package_analysis.training.print_audit.train import calibrate, summarize
from package_analysis.training.print_audit.variants import requests


class PrintTests(unittest.TestCase):
    def test_number_comparison(self):
        self.assertFalse(discrepancy("10.0", "10"))
        self.assertTrue(discrepancy("1", "0.1"))
        for text in ("", "mg", "10.2.4", "0."):
            self.assertIsNone(discrepancy(text, "10"))

    def test_one_digit(self):
        for text in ["0.1", "500", "250", "5", "10"]:
            for seed in range(20):
                altered = changed_number(text, seed)
                self.assertTrue(discrepancy(altered, text))
                self.assertEqual(sum(a != b for a, b in zip(text, altered)), 1)
                self.assertEqual(text.find("."), altered.find("."))

    def test_uncertain_and_numeric_line(self):
        self.assertEqual(line_result("10 mg", "10mg", 0.96)["comparison"], "same")
        self.assertEqual(
            line_result("20 tablets", "10 tablets", 0.9)["comparison"], "verify printed numbers"
        )
        self.assertEqual(line_result("20 tablets", "10 tablets", 0.4)["comparison"], "uncertain")

        self.assertEqual(line_result("1.0 g", "10 g", 0.95)["comparison"], "verify printed numbers")

    def test_natural_claims(self):
        labels = json.loads((CATALOG.parent / "print_variants.json").read_text())
        with (OUT / "natural.csv").open() as f:
            rows = list(csv.DictReader(f))
        with (OUT / "alignments.csv").open() as f:
            fit = {r["uid"] for r in csv.DictReader(f) if r["split"] in {"train", "val"}}
        self.assertFalse(fit.intersection(r["uid"] for r in rows))
        self.assertCountEqual(
            [(r["uid"], r["actual"], r["claim"], r["condition"]) for r in rows],
            requests(labels),
        )
        self.assertEqual(
            Counter(r["condition"] for r in rows), {"wrong_strength": 44, "matching": 74}
        )
        summary = json.loads((OUT / "natural.json").read_text())
        counts = Counter()
        for r in rows:
            family = r["actual"].split("-")[0]
            self.assertEqual(family, r["claim"].split("-")[0])
            self.assertEqual(r["actual"] == r["claim"], r["condition"] == "matching")
            self.assertEqual(bool(r["flags"]), r["result"] == "Review")
            counts[family, r["condition"], r["result"]] += 1
        self.assertEqual(
            dict(counts),
            {
                (family, condition, result): n
                for family, group in summary.items()
                for condition, values in group.items()
                for result, n in values.items()
            },
        )

    def test_unsupported_and_partial(self):
        self.assertEqual(status(["logo"], ["logo", "dosage"], []), "Inconclusive")
        self.assertEqual(status([], ["dosage"], ["logo"]), "Review")
        report = inspect(None, "flumox")
        self.assertEqual(report["result"], "Inconclusive")
        self.assertEqual(set(report["available_variants"]), {"flumox-500", "flumox-1000"})

    def test_feature_schema(self):
        patch = np.full((32, 64, 3), 125, np.uint8)
        for kind in KINDS:
            row = feature_row(patch, patch, kind, "10", ("20", 0.9))
            self.assertEqual(len(row), 24)
            self.assertTrue(np.isfinite(row).all())
            self.assertEqual(row[-2:], [0.9, 0.0])

    def test_threshold_uses_max_per_photo(self):
        rows = [dict(uid=str(i), case="original", kind="logo") for i in range(20)]
        rows.extend(
            [
                dict(uid="0", case="original", kind="dosage"),
                dict(uid="0", case="control", kind="logo"),
                dict(uid="0", case="altered", kind="logo"),
            ]
        )
        scores = np.array([0.01] * 19 + [0.12, 0.14, 0.05, 0.5])
        t = calibrate(rows, scores)
        self.assertEqual(t, 0.12)
        result = summarize(rows, scores, t)
        self.assertEqual(result["photos_flagged"], 1)
        self.assertEqual(result["original_photos"], 20)

    def test_annotations_reference_only(self):
        with (V1 / "manifest.csv").open() as f:
            refs = {r["uid"] for r in csv.DictReader(f) if r["role"] == "ref"}
        for specs in catalog().values():
            for spec in specs.values():
                self.assertIn(spec["uid"], refs)
                self.assertEqual("dosage" in spec["regions"], bool(spec["number"]))
                for x, y, u, v in spec["regions"].values():
                    self.assertTrue(0 <= x < u <= 480 and 0 <= y < v <= 240)

    def test_frozen_selection_and_pairs(self):
        runs = json.loads((OUT / "validation.json").read_text())
        self.assertEqual(len(runs), 20)
        model = json.loads((OUT / "selected.json").read_text())
        run = runs[model["iteration"] - 1]
        self.assertEqual(run["threshold"], model["threshold"])
        self.assertGreaterEqual(run["macro_sensitivity"], max(r["macro_sensitivity"] for r in runs))
        with (OUT / "scores.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertFalse(any(r["split"] == "train" for r in rows))

        def pairs(case):
            return sorted((r["uid"], r["kind"], r["action"]) for r in rows if r["case"] == case)

        self.assertEqual(pairs("altered"), pairs("control"))


if __name__ == "__main__":
    unittest.main()
