"""Only policy and software fixtures. No physical evidence is synthesized for training."""

import contextlib
import io
import json
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

from screening.calibrate import HERE
from screening.evaluate import evaluate, summarize
from screening.fusion import WEIGHTS, Evidence, compare, fuse, unavailable
from screening.replay import replay, simulated
from screening.screen import photo, screen

YES = Evidence("support", "fixture", 90)
NO = Evidence("review", "fixture", 35)
NA = unavailable("fixture")


class PolicyTests(unittest.TestCase):
    def test_every_combination(self):
        for states in product([YES, NO, NA], repeat=3):
            result = fuse(dict(zip(WEIGHTS, states)))
            self.assertEqual(
                result["decision"],
                "review" if NO in states else "inconclusive" if NA in states else "consistent",
            )
            self.assertEqual(result["consistency_index"] is None, NA in states)
            self.assertEqual(result["authenticity"], "undetermined")
            self.assertEqual(result["disagreement"], YES in states and NO in states)
        self.assertEqual(fuse({})["decision"], "inconclusive")

    def test_plan_conflict(self):
        example = simulated()["examples"]["spectral_conflict"]
        self.assertEqual(example["consistency_index"], 67.8)
        self.assertEqual(example["decision"], "review")
        self.assertTrue(example["disagreement"])

    def test_bad_evidence(self):
        for score in (float("nan"), -5, 101, None, 25):
            with self.assertRaises(ValueError):
                Evidence("support", "invalid", score)
        with self.assertRaises(ValueError):
            fuse({}, required=())
        with self.assertRaises(ValueError):
            fuse({}, required=("pill", "pill"))

    def test_measurement_scales(self):
        for name, field, label, anchor in [
            ("pill", "anomaly_score", "identified", 0.3),
            ("package", "score", "closest", 0.7),
            ("spectrum", "distance", "cnn_product", 0.3),
        ]:
            row = {
                field: anchor,
                label: "A",
                "claim": "A",
                "threshold": 0.5,
                "ambiguous_id": False,
                "result": "Consistent",
            }
            scale = {"median": anchor, "threshold": 0.5}
            self.assertAlmostEqual(compare(name, row, "A", scale).consistency, 75)
            other = compare(name, {**row, label: "B"}, "A", scale)
            self.assertEqual(other.status, "review")
            self.assertIsNone(other.consistency)
            self.assertEqual(compare(name, {**row, field: 1 - anchor}, "A", scale).status, "review")
            for value in (float("inf"), float("nan"), -1):
                self.assertEqual(
                    compare(name, {**row, field: value}, "A", scale).status, "inconclusive"
                )
            for median in (0.5, None):
                self.assertEqual(
                    compare(name, row, "A", dict(scale, median=median)).status, "inconclusive"
                )
            self.assertEqual(
                compare(name, row, "A", dict(scale, threshold=0.6)).status, "inconclusive"
            )

    def test_claim_binding_and_abstention(self):
        scale = dict(median=0.7, threshold=0.5)
        row = dict(claim="A", threshold=0.5, closest="A", score=0.7, result="Consistent")
        self.assertEqual(compare("package", row, "B", scale).status, "inconclusive")
        for variant in [dict(score=0.51), dict(result="Inconclusive")]:
            self.assertEqual(
                compare("package", dict(row, **variant), "A", scale).status, "inconclusive"
            )
        row = dict(identified="A", threshold=0.5, ambiguous_id=True, anomaly_score=0.4)
        self.assertEqual(compare("pill", row, "A", scale).status, "inconclusive")
        self.assertEqual(compare("pill", dict(row, anomaly_score=0.5), "A", scale).status, "review")

    def test_unpaired_replay(self):
        results = replay()
        self.assertEqual(results, json.loads((HERE / "evaluation/unpaired.json").read_text()))
        self.assertEqual(sum(results["partial_screen_decisions"].values()), 1337)
        self.assertNotIn("consistent", results["partial_screen_decisions"])
        self.assertIsNone(results["fused_accuracy"])

    def test_ablation_denominators(self):
        result = summarize(
            [(True, dict(pill=YES, package=YES)), (False, dict(pill=YES, package=YES, spectrum=NO))]
        )
        self.assertEqual(len(result), 7)
        self.assertEqual(result["pill+package"]["mismatches_passed"], 1)
        full = result["pill+package+spectrum"]
        self.assertEqual(
            (full["coverage"], full["correct_fraction"], full["mismatches_flagged"]), (0.5, 0.5, 1)
        )
        with self.assertRaises(ValueError):
            summarize([])


class FieldKitTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.kit = Path(temp.name)
        (self.kit / "catalog.csv").write_text(
            "product_id,pill_id,package_name,gallery\nA,X,Y,mobile\n"
        )
        (self.kit / "specimens.csv").write_text("sample_id,package_id,product_id\nA2,box,hidden\n")
        (self.kit / "photos.csv").write_text(
            "sample_id,pair_id,qc\nA2,p1,pass\nA2,p2,fail\nB2,p3,pass\n"
        )

    def test_link_and_qc(self):
        for choice in [None, "p2", "p3", "unknown"]:
            with self.assertRaises(ValueError):
                photo(self.kit, "photos.csv", "sample_id", "A2", "pair_id", choice)
        self.assertEqual(
            photo(self.kit, "photos.csv", "sample_id", "A2", "pair_id", "p1")["qc"], "pass"
        )
        with patch("screening.screen.pill_result") as pill:
            self.assertEqual(screen(self.kit, "A2", "unknown")["decision"], "inconclusive")
            self.assertEqual(screen(self.kit, "unknown", "A")["decision"], "inconclusive")
            with (self.kit / "catalog.csv").open("a") as f:
                f.write("B,X,Z,mobile\n")
            self.assertEqual(screen(self.kit, "A2", "A")["decision"], "inconclusive")
            pill.assert_not_called()

    def test_unavailable_and_alert(self):
        with (
            patch("screening.screen.pill_result", return_value=NO),
            patch("screening.screen.package_result", side_effect=OSError()),
        ):
            result = screen(self.kit, "A2", "A")
            self.assertEqual(result["decision"], "review")
            self.assertEqual(result["unresolved"], ["package", "spectrum"])
            self.assertIsNone(result["consistency_index"])

    def test_sensor_to_decision_and_evaluation(self):
        import numpy as np
        import torch

        from spectral_analysis.sensor import BANDS, SETTINGS, join_specimens, train
        from spectral_analysis.tests.test_spectral import fixture, prepare

        torch.set_num_threads(2)
        features, meta = prepare()
        # Give validation two non-identical matched distances.
        features.loc[features.sample_id == "B1", BANDS] += 0.03
        features.loc[features.sample_id == "A0", BANDS] = np.arange(18) / 100 + 0.34
        features.loc[features.sample_id == "A1", BANDS] = np.arange(18) / 100 + 0.35
        data = join_specimens(features, meta).assign(**dict.fromkeys(SETTINGS, "fixed"))
        with contextlib.redirect_stdout(io.StringIO()):
            train(data, self.kit)
        meta.to_csv(self.kit / "specimens.csv", index=False)
        scans = fixture().replace({"sample_id": {"A": "A2"}})
        scans.to_csv(self.kit / "spectral_readings.csv", index=False)
        (self.kit / "challenges.csv").write_text(
            "trial_id,split,sample_id,claimed_product_id,presented_package_id,expected_consistency\nt1,test,A2,A,A2,1\n"
        )
        limits = dict(min_span=20, saturation=200, max_sd=0.1)
        with (
            patch("screening.screen.pill_result", return_value=YES),
            patch("screening.screen.package_result", return_value=YES),
        ):
            result = evaluate(self.kit, self.kit, **limits)
            self.assertEqual(result["trials"][0]["decision"], "consistent")
            self.assertEqual(result["trials"][0]["evidence"]["spectrum"]["observed"], "A")
            scans.iloc[:4].to_csv(self.kit / "spectral_readings.csv", index=False)
            self.assertEqual(
                screen(self.kit, "A2", "A", model_dir=self.kit, **limits)["decision"],
                "inconclusive",
            )
            meta.loc[meta.sample_id == "A2", "group_id"] = "changed"
            meta.to_csv(self.kit / "specimens.csv", index=False)
            with self.assertRaisesRegex(ValueError, "splits"):
                evaluate(self.kit, self.kit, **limits)
