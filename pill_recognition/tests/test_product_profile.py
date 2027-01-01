"""Product verification, calibration and saved evaluation invariants."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from pill_recognition.models import product_profile as pp
from pill_recognition.scripts.evaluate_product_references import plan
from pill_recognition.scripts.prepare_mixed_view import REPORT, read_rows
from pill_recognition.scripts.report_product_profile import count
from pill_recognition.training.pill_photos import prepare_photos
from pill_recognition.training.product_data import MODEL, OUT
from pill_recognition.training.train_product_profile import threshold


class ProductProfileTests(unittest.TestCase):
    def test_density_ignores_both_faces_of_own_product(self):
        bank = np.zeros((5, 2, 896), np.float32)
        for i in range(5):
            for start, _ in pp.SCALES:
                bank[i, :, start + i] = 1
        profiles = pp.profiles(bank, bank)
        np.testing.assert_allclose(profiles[:, :3], 1)
        np.testing.assert_allclose(profiles[:, 3:], 0)
        np.testing.assert_allclose(pp.profiles(bank[:1].copy(), bank)[:, 3:], 0.25)

    def test_profile_conditions_identical_comparisons(self):
        x = np.zeros((2, 36))
        x[:, 32:35] = 0.9
        out = pp.features(x, np.array([[0.2] * 6, [0.8] * 6]))
        self.assertGreater(out[1, 42], out[0, 42])
        x[0, 0] = np.nan
        with self.assertRaises(ValueError):
            pp.features(x, np.ones((2, 6)))

    def test_order_and_face_assignment(self):
        x = np.array([[6.0, -5.0], [-4.0, 5.0]])
        rivals = np.array([3.0, 1.0])
        score = pp.deviation(x, rivals, 0.5)
        self.assertAlmostEqual(score, pp.deviation(x[::-1], rivals[::-1], 0.5))
        self.assertAlmostEqual(score, pp.deviation(x[:, ::-1], rivals, 0.5))
        self.assertGreater(pp.deviation(x[[0, 0]], rivals, 0.5), score)
        self.assertLess(pp.deviation(x[:1], rivals[:1], 0.5), 0.1)
        with self.assertRaises(ValueError):
            pp.deviation(x[:1], rivals, 0.5)

    def test_validation_budget_including_ties(self):
        values = np.ones(60)
        self.assertGreater(threshold(values), 1)
        values[:20] = np.arange(20) / 20
        self.assertLessEqual(np.sum(values[:20] >= threshold(values)), 1)
        with self.assertRaises(ValueError):
            threshold(np.array([np.nan, 1, 0]))

    def test_single_photo_does_not_create_a_second_view(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "a.png"
            Image.fromarray(np.tile(np.arange(160, dtype=np.uint8), (160, 1))).save(path)
            self.assertEqual(len(prepare_photos([path], d, set())), 1)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                prepare_photos([path, path], d, set())

    def test_reference_separation_and_coverage(self):
        rows = {r["example"]: r for r in read_rows(REPORT / "combined.csv")}
        jobs = plan(rows)
        self.assertNotIn("green_2A_6", jobs)
        self.assertNotIn("example_17", jobs)
        self.assertNotIn("example_15", jobs)
        audit = read_rows(OUT / "external.csv")
        scored = [r for r in audit if r["status"] == "scored"]
        self.assertEqual({r["example"] for r in scored}, set(jobs))
        self.assertEqual(count(scored), json.loads((OUT / "audit.json").read_text())["external"])
        self.assertTrue(all(r["flagged"] == "" for r in audit if r["status"] != "scored"))
        rows["example_13"]["source"] = "dea"
        with self.assertRaisesRegex(ValueError, "source overlap"):
            plan(rows)

    def test_trial_selection_and_replay(self):
        trials = json.loads((OUT / "trials.json").read_text())
        self.assertEqual(len({(r["C"], r["conflict"]) for r in trials}), 20)
        self.assertTrue(all("test" not in t and "published" not in t for t in trials))
        selected = json.loads(MODEL.read_text())
        self.assertEqual(selected["utility"], max(t["utility"] for t in trials))
        results = json.loads((OUT / "results.json").read_text())
        for split, name in [("val", "validation"), ("test", "test")]:
            records = read_rows(OUT / f"{split}.csv")
            for mode, cut in selected["cuts"].items():
                flags = np.array([float(r[mode + "_score"]) >= cut for r in records])
                np.testing.assert_array_equal(flags, [int(r[mode]) for r in records])
                false, random, hard = [int(a.sum()) for a in np.split(flags, 3)]
                actual = results[name][mode]
                self.assertEqual(
                    (false, random, hard),
                    (
                        actual["false_flags"],
                        actual["random_detected"],
                        actual["lookalike_detected"],
                    ),
                )
                if name == "validation":
                    self.assertLessEqual(false, actual["n_per_group"] * 0.05)
