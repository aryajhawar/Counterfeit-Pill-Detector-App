"""Regression tests for the blister model and its two disjoint challenges."""

import csv
import json
import unittest
from collections import Counter

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

from package_analysis.models.foil import (
    combine_digits,
    decision,
    digit_views,
    normalized,
    predict_head,
    stroke_features,
)
from package_analysis.scripts.inspect_blister import inspect
from package_analysis.training.foil.data import GROUPS, OUT, REGIONS
from package_analysis.training.foil.evaluate import check_comparison, paired
from package_analysis.training.foil.train import calibrate, export, summarize


def read_csv(name):
    with (OUT / name).open() as stream:
        return list(csv.DictReader(stream))


class BlisterTests(unittest.TestCase):
    def test_stable_for_uniform_input(self):
        image = np.full((12, 30, 3), 170, np.uint8)
        self.assertTrue(np.all(normalized(image) == 127))
        features = stroke_features(image, image)
        self.assertEqual(len(features), 27)
        self.assertTrue(np.isfinite(features).all())

    def test_ocr_votes(self):
        im = np.random.default_rng(0).integers(0, 255, (16, 31, 3), np.uint8)
        for a, b in zip(digit_views(im, "150"), digit_views(im, "250"), strict=True):
            np.testing.assert_array_equal(a, b)
        votes = [("2", 0.9), ("2", 0.8), ("1", 0.99), ("", 0.0)]
        for expected in ("1", "2"):
            text, support, _ = combine_digits(votes, expected)
            self.assertEqual(text, "2")
            self.assertLess(support, 0.5)
        self.assertEqual(combine_digits([], "2")[0], "")

    def test_deferral_and_priority(self):
        model = {"heads": {"dosage": {"threshold": 0.5}}}
        spec = dict(regions={"dosage": [0, 0, 1, 1]}, unit="mg")

        def verdict(text, quality, score):
            rows = [dict(kind="dosage", expected="10", read=text, confidence=quality)]
            return decision(rows, [score], model, spec)["result"]

        self.assertEqual(verdict("10", 0.5, 0.5), "No visual discrepancy detected")
        self.assertEqual(verdict("10", 0.49, 0.5), "Inconclusive")
        self.assertEqual(verdict("100", 0.99, 0.15), "Inconclusive")
        self.assertEqual(verdict("", 0, 0.51), "Review")
        self.assertEqual(decision([], [], model, spec)["result"], "Inconclusive")
        self.assertEqual(inspect(None, "unlisted")["result"], "Inconclusive")

    def test_export_parity(self):
        x = np.random.default_rng(2).normal(size=(100, 7)).astype("float32")
        y = x[:, 1] > 0
        cols = np.array([1, 3, 6])
        clf = GradientBoostingClassifier(n_estimators=6, random_state=7).fit(x[:, cols], y)
        head = json.loads(json.dumps(export(clf, cols)))
        np.testing.assert_allclose(predict_head(x, head), clf.predict_proba(x[:, cols])[:, 1])

    def test_threshold_accounts_for_originals(self):
        tags = ["control", "original", "altered"]
        cutoff = calibrate(tags, np.array([0.01, 0.65, 0.8]))
        self.assertTrue(0.65 <= cutoff < 0.8)
        with self.assertRaises(ValueError):
            calibrate(tags[:2], np.array([0.0, 0.4]))

    def test_enrollment_and_splits(self):
        specs = json.loads(REGIONS.read_text())
        seen = set()
        for group in GROUPS.values():
            self.assertFalse(seen.intersection(group))
            seen.update(group)
        self.assertEqual(set(specs), seen)
        references = {r["uid"] for r in specs.values()}
        attempts = read_csv("alignments.csv")
        self.assertEqual(len(attempts), len({r["uid"] for r in attempts}))
        self.assertFalse(references.intersection(r["uid"] for r in attempts))
        for r in attempts:
            self.assertIn(r["product"], GROUPS[r["split"]])
        for spec in specs.values():
            self.assertEqual("dosage" in spec["regions"], bool(spec["number"]))
            for x, y, u, v in spec["regions"].values():
                self.assertTrue(0 <= x < u <= 480 and 0 <= y < v <= 240)

    def test_frozen_evaluation(self):
        runs = json.loads((OUT / "validation.json").read_text())
        self.assertEqual([r["iteration"] for r in runs], list(range(1, 21)))
        winner = max(runs, key=lambda r: r["objective"])
        model = json.loads((OUT / "selected.json").read_text())
        self.assertEqual(model["iteration"], winner["iteration"])
        for kind, head in model["heads"].items():
            self.assertEqual(head["threshold"], winner["thresholds"][kind])
        result = json.loads((OUT / "results.json").read_text())
        for split, n in (("external", 40), ("holdout", 160)):
            rows = [r for r in read_csv("scores.csv") if r["split"] == split]
            paired(rows)
            if split == "external":
                self.assertEqual(len(check_comparison(rows)), 24)
            stats = summarize(rows, [float(r["score"]) for r in rows], model)
            for key, v in stats.items():
                self.assertEqual(result[split][key], v)
            photos = [r for r in read_csv("photos.csv") if r["split"] == split]
            self.assertEqual(len(photos), n)
            self.assertEqual(Counter(r["result"] for r in photos), result[split]["outcomes"])
            for r in photos:
                if r["aligned"] == "0":
                    self.assertEqual(r["result"], "Inconclusive")


if __name__ == "__main__":
    unittest.main()
