"""Tests for the calibrated ensemble, OCR conflict handling, and fixed evaluation cohorts."""

import csv
import json
import unittest
from unittest.mock import patch

import numpy as np

from package_analysis.models.foil_consensus import finish, resolve
from package_analysis.models.foil_ensemble import blend, calibrated
from package_analysis.models.foil_evidence import details
from package_analysis.scripts.inspect_ensemble import inspect
from package_analysis.training.foil_ensemble.data import OUT, RECOVERY
from package_analysis.training.foil_ensemble.train import diagnostics
from package_analysis.training.foil_ensemble.vision import votes


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def config():
    return json.loads((OUT / "selected.json").read_text())


class EnsembleTests(unittest.TestCase):
    def test_confidence_monotonic(self):
        for head in config()["heads"].values():
            s = np.tile(np.linspace(0, 1, 32)[:, None], (1, 4))
            p = calibrated(s, head)
            self.assertTrue((np.diff(p) >= 0).all())
            self.assertTrue((p >= 0).all() and (p <= 1).all())

    def test_invalid_scores(self):
        with self.assertRaises(ValueError):
            blend([dict(kind="logo")], np.full((1, 4), np.nan), config())

    def test_invalid_claim(self):
        self.assertEqual(inspect(None, "unknown")["result"], "Inconclusive")

    def test_ocr_independent_of_expected(self):
        r = dict(
            kind="dosage",
            expected="10",
            read="10",
            confidence=0.95,
            recovered="10",
            support=0.8,
            margin=0.8,
            votes=9,
            ink=["10", 0.8, 0.8, 8],
            vision=[("100", 1.0), ("100", 1.0)],
        )
        self.assertFalse(resolve(r)[1])
        self.assertEqual(
            finish([r], [0.01], config(), dict(regions={"dosage": []}, unit="mg"))["result"],
            "Inconclusive",
        )
        r.update(vision=[("10", 1.0), ("10", 1.0)], expected="20")
        self.assertEqual(resolve(r)[:2], ("10", True))
        self.assertEqual(
            finish([r], [0.01], config(), dict(regions={"dosage": []}, unit="mg"))["result"],
            "Inconclusive",
        )

    def test_no_vision_fallback_clearance(self):
        from package_analysis.scripts.inspect_ensemble import compare

        sample = np.zeros((14, 24, 3), np.uint8)

        def feature(rows, images, net):
            rows[0].update(read="10", confidence=1.0)
            return np.zeros((1, 75))

        base = "package_analysis.scripts.inspect_ensemble."
        with (
            patch(base + "features", side_effect=feature),
            patch(base + "recover", return_value=[("10", 1.0, 1.0, 10)]),
            patch(base + "read_ink", return_value=[("10", 1.0, 1.0, 8)]),
            patch(base + "recognize", side_effect=FileNotFoundError),
            patch(base + "blend", return_value=np.array([0.01])),
        ):
            result = compare(
                {"dosage": (sample, sample)},
                "",
                dict(number="10", unit="mg", regions={"dosage": []}),
                config(),
                (None, "cpu"),
                False,
            )
        self.assertEqual(result["result"], "Inconclusive")
        self.assertFalse(result["fields"]["dosage"]["confirmed"])

    def test_ocr_fragments(self):
        data = [
            dict(text="1", confidence=1.0, y=0.10),
            dict(text="5", confidence=1.0, y=0.12),
            dict(text="1,5", confidence=0.9, y=0.35),
        ]
        self.assertEqual(votes(data), [("1.5", 0.9)])

    def test_flat_descriptors(self):
        a = np.full((12, 18, 3), 60, np.uint8)
        x = details(a, a, "typography")
        self.assertEqual(len(x), 283)
        self.assertTrue(np.isfinite(x).all())

    def test_selection(self):
        history = json.loads((OUT / "validation.json").read_text())
        self.assertEqual([r["iteration"] for r in history], list(range(1, 21)))
        self.assertEqual(
            max(history, key=lambda r: r["objective"])["iteration"], config()["iteration"]
        )

    def test_recompute_heldout_metrics(self):
        results = json.loads((OUT / "results.json").read_text())
        data = table(OUT / "scores.csv")
        photos = table(OUT / "photos.csv")
        previous = table(RECOVERY / "photos.csv")
        self.assertCountEqual(
            [(r["uid"], r["route"], r["reference"]) for r in photos],
            [(r["uid"], r["route"], r["reference"]) for r in previous],
        )
        for r in photos:
            if r["route"] == "none":
                self.assertEqual(r["result"], "Inconclusive")
            if r["result"] == "No visual discrepancy detected":
                self.assertFalse(r["missing"])
                if r["expected"]:
                    self.assertEqual(r["confirmed"], "True")
            if r["expected"] != r["template"]:
                self.assertIn("variant", r["flags"])
        for split in ("external", "holdout"):
            rows = [r for r in data if r["split"] == split and r["route"] == "primary"]
            x = np.array(
                [[float(r[k]) for k in ("foil", "recovery", "local", "combined")] for r in rows]
            )
            p = blend(rows, x, config())
            np.testing.assert_allclose(p, [float(r["score"]) for r in rows])
            self.assertEqual(diagnostics(rows, p), results[split]["calibration"]["ensemble"])
            subset = [r for r in rows if r["case"] in ("control", "altered")]
            correct = sum((r["case"] == "altered") == bool(int(r["review"])) for r in subset)
            self.assertAlmostEqual(correct / len(subset), results[split]["standard"]["balanced"])


if __name__ == "__main__":
    unittest.main()
