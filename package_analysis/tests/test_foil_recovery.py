"""Check scoring, numeric safeguards, frozen split boundaries and routing without image downloads."""

import csv
import json
import unittest
from collections import Counter
from unittest.mock import patch

import numpy as np

from package_analysis.models.foil_digits import consensus, panels
from package_analysis.models.foil_motion import extra
from package_analysis.scripts.inspect_recovery import finish, inspect, readout
from package_analysis.training.foil_recovery.data import OUT, PRIOR, REGIONS
from package_analysis.training.foil_recovery.evaluate import comparison
from package_analysis.training.foil_recovery.gallery import match_alternate
from package_analysis.training.foil_recovery.train import enrich, summarize


def table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


class RecoveryTests(unittest.TestCase):
    def test_local_measurements(self):
        x = np.full((20, 60, 3), 150, np.uint8)
        x[4:16, 8:36:5] = 45
        for y in (x, x.copy() * 0, np.roll(x, 2, axis=1)):
            comp = extra(x, y)
            self.assertTrue(np.isfinite(comp).all())
            self.assertEqual(len(comp), 171)
        self.assertTrue(np.all(extra(x, x)[-66:] == 0))

    def test_digits_ignore_expected_value(self):
        self.assertEqual(consensus([]), ("", 0.0, 0.0, 0))
        text, _, margin, count = consensus([("15", 0.9), ("1,5", 0.95), ("1.5", 0.8), ("", 1)])
        self.assertEqual((text, count), ("1.5", 2))
        self.assertGreater(margin, 0)
        im = np.full((20, 50, 3), 127, np.uint8)
        self.assertEqual(len(list(panels(im, "", 3))), 10)

    def test_conflicting_or_unreadable_is_not_a_match(self):
        r = dict(
            kind="dosage",
            expected="10",
            read="10",
            confidence=0.89,
            recovered="100",
            votes=6,
            support=0.63,
            margin=0.5,
        )
        self.assertEqual(readout(r), ("", False))
        spec = dict(regions={"dosage": []}, unit="mg")
        model = dict(heads={"dosage": {"threshold": 0.5}})
        self.assertEqual(finish([r], [0.2], model, spec)["result"], "Inconclusive")
        self.assertEqual(finish([r], [0.9], model, spec)["result"], "Review")
        r.update(read="", confidence=0)
        self.assertEqual(finish([r], [0.1], model, spec)["result"], "Inconclusive")
        r.update(recovered="10")
        self.assertEqual(
            finish([r], [0.1], model, spec)["result"], "No visual discrepancy detected"
        )
        r.update(margin=0.08)
        self.assertEqual(finish([r], [0.1], model, spec)["result"], "Inconclusive")

    def test_enrich_ignores_target(self):
        def matrix(target):
            r = [dict(kind="dosage", expected="20", read="10", target=target)]
            return enrich(r, np.zeros((1, 75)), np.zeros((1, 171)), [("10", 0.6, 0.4, 7)])[1]

        np.testing.assert_array_equal(matrix("20"), matrix("10"))
        self.assertEqual(matrix("10").shape, (1, 252))

    def test_unknown_and_missing_fit(self):
        self.assertEqual(inspect(None, "unknown")["result"], "Inconclusive")
        im = np.zeros((128, 128, 3), np.uint8)
        with patch(
            "package_analysis.training.foil_recovery.gallery.gallery",
            return_value={"foo": ["a", "b"]},
        ):
            self.assertIsNone(match_alternate(im, "foo", {"1": {"uid": "b"}}, {}))
            with self.assertRaises(ValueError):
                match_alternate(im, "foo", {"1": {"uid": "wrong"}}, {})

    def test_no_reference_reuse(self):
        secondary = json.loads((OUT / "references.json").read_text())
        specs = json.loads(REGIONS.read_text())
        seen = {r["uid"] for r in table(PRIOR / "alignments.csv")}
        seen.update(s["uid"] for s in specs.values())
        for product, candidates in secondary.items():
            for spec in candidates.values():
                self.assertNotIn(spec["uid"], seen)
                seen.add(spec["uid"])
                self.assertEqual(set(spec["regions"]), set(specs[product]["regions"]))
                for x, y, u, v in spec["regions"].values():
                    self.assertTrue(0 <= x < u <= 480 and 0 <= y < v <= 240)

    def test_frozen_model_and_measurements(self):
        history = json.loads((OUT / "validation.json").read_text())
        model = json.loads((OUT / "selected.json").read_text())
        self.assertEqual([r["iteration"] for r in history], list(range(1, 21)))
        winner = max(history, key=lambda r: r["objective"])
        self.assertEqual(model["iteration"], winner["iteration"])
        self.assertEqual(
            {k: v["threshold"] for k, v in model["heads"].items()}, winner["thresholds"]
        )
        results = json.loads((OUT / "results.json").read_text())
        for split in ("external", "holdout"):
            rows = [r for r in table(OUT / "scores.csv") if r["split"] == split]
            comparison(rows)
            stats = summarize(rows, [float(r["score"]) for r in rows], model)
            for key, value in stats.items():
                self.assertEqual(results[split][key], value)

    def test_original_routes_are_preserved(self):
        secondary = json.loads((OUT / "alternate.json").read_text())
        previous = {r["uid"]: r for r in table(PRIOR / "photos.csv")}
        photos = table(OUT / "photos.csv")
        self.assertCountEqual([r["uid"] for r in photos], previous.keys())
        self.assertEqual(set(secondary), {r["uid"] for r in photos if r["route"] == "alternate"})
        for r in photos:
            old = previous[r["uid"]]
            self.assertEqual(r["previous"], old["result"])
            self.assertEqual(r["route"] == "primary", old["aligned"] == "1")
            if r["route"] == "none":
                self.assertEqual(r["result"], "Inconclusive")
            if r["template"] and r["template"] != r["expected"]:
                self.assertIn("variant", r["flags"])
                self.assertEqual(r["result"], "Review")
            if r["result"] == "No visual discrepancy detected":
                self.assertFalse(r["missing"])
                if r["expected"]:
                    self.assertEqual(r["confirmed"], "True")
        results = json.loads((OUT / "results.json").read_text())
        for split in ("external", "holdout"):
            self.assertEqual(
                Counter(r["result"] for r in photos if r["split"] == split),
                results[split]["outcomes"],
            )


if __name__ == "__main__":
    unittest.main()
