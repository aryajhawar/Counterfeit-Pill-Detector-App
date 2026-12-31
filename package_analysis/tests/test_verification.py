import json
import unittest

import numpy as np

from package_analysis.metadata_extraction import review, text_scores
from package_analysis.models.boundary import canvas, cutout
from package_analysis.reference_matching import assess, product_max
from package_analysis.scripts.stress_verification import change
from package_analysis.training.pack_data import OUT
from package_analysis.training.train_verification import calibrate, claims, metrics


class VerificationTests(unittest.TestCase):
    def test_claims_are_hard_and_do_not_mutate_inputs(self):
        matrix = np.array([[0.5, 0.7, 0.6], [0.3, 0.9, 0.4]])
        labels = np.array([0, 1])
        pos, neg, wrong = claims(matrix, labels)
        np.testing.assert_equal(pos, [0.5, 0.9])
        np.testing.assert_equal(neg, [0.7, 0.4])
        np.testing.assert_equal(wrong, [1, 2])
        self.assertEqual(metrics(matrix, labels, 0.55)["balanced"], 0.5)
        self.assertEqual(matrix[0, 0], 0.5)

    def test_unknown_text_does_not_count_as_a_match(self):
        q = {"text": [], "codes": []}
        r = dict(q, text=["Brand 10mg", "EXP 01/28", "Lot AB32"])
        self.assertEqual(text_scores([q], [r])[0, 0], 0)
        self.assertEqual(review(q, [r], "Brand")["comparison"]["dosage"], "unknown")
        diff = review(dict(q, text=["Brand 20mg", "Lot J19"]), [r], "Brand")
        self.assertEqual(diff["comparison"]["dosage"], "review")
        self.assertIn("possible", diff["comparison"]["lot"])

    def test_stability_and_fallback(self):
        image = np.full((300, 500, 3), 200, np.uint8)
        crop, mask, ok = cutout(image, [1, 1, 1, 1])
        self.assertFalse(ok)
        self.assertEqual(assess(0.9, 0.5, ok), "Inconclusive")
        self.assertEqual(canvas(crop).shape, (224, 224, 3))
        alt = change(image, mask, 41)
        np.testing.assert_equal(alt[mask > 0], image[mask > 0])
        self.assertFalse(np.array_equal(alt, image))

    def test_three_way_threshold(self):
        t = calibrate(np.array([0.9, 0.7]), np.array([0.2, 0.3]))
        self.assertEqual(assess(t, t), "Inconclusive")
        self.assertEqual(assess(float("nan"), t), "Inconclusive")
        self.assertEqual(assess(0.8, t), "Consistent")
        self.assertEqual(assess(0.1, t), "Suspicious")

    def test_gallery_max_and_checkpoint(self):
        mat = product_max(np.array([[0.2, 0.4, 0.9]]), np.array(["a", "b", "a"]), ["b", "a"])
        np.testing.assert_equal(mat, [[0.4, 0.9]])
        report = json.loads((OUT / "validation.json").read_text())
        self.assertEqual(len(report), 20)
        with np.load(OUT / "selected.npz") as model:
            run = report[int(model["iteration"]) - 1]
            self.assertEqual(run["threshold"], float(model["threshold"]))
            self.assertEqual(model["projection"].shape, (run["width"], 512))


if __name__ == "__main__":
    unittest.main()
