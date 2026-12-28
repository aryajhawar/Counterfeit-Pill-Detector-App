import unittest
from unittest.mock import patch

import numpy as np
import torch

from pill_recognition.scripts.prepare_published_pills import face
from pill_recognition.training import evaluate_published_pills as pilot
from pill_recognition.training.train_authenticity import COLUMNS


class PublishedPillsTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(example=str(i), product="example", source=s, published_label=label,
                 original_a=f"{i}_a", original_b=f"{i}_b")
            for i, (s, label) in enumerate([
                ("study", "counterfeit"), ("study", "presumed_authentic"),
                ("dea", "counterfeit"), ("fda", "agency_authentic")])
        ]

    def test_isolation(self):
        self.assertFalse(set(COLUMNS).issubset(self.rows[0]))
        self.rows[2]["original_a"] = self.rows[1]["original_b"]
        with self.assertRaisesRegex(ValueError, "leakage"):
            pilot.split(self.rows)

    def test_unverified_controls(self):
        self.rows[1]["published_label"] = "genuine"
        with self.assertRaisesRegex(ValueError, "labels"):
            pilot.split(self.rows)

    def test_holdout_never_enters_fit(self):
        x = torch.tensor([[1.], [-1.], [2.], [-3.]])
        with patch.object(pilot, "fit_head", wraps=pilot.fit_head) as fit:
            result = pilot.benchmark(self.rows, x)
        torch.testing.assert_close(fit.call_args.args[0], x[:2])
        self.assertIsNone(result["verified_accuracy"])
        self.assertEqual(result["held_out"]["n"], 2)
        self.assertEqual(result["held_out"]["correct"], 2)

    def test_mask_removes_outside_colors(self):
        a = np.zeros((140, 140, 3), dtype=np.uint8)
        b = a.copy()
        b[:30, :, 1] = 255
        b[31, 31, 2] = 255
        box = (70, 70, 40, 40)
        np.testing.assert_array_equal(face(a, box), face(b, box))
        with self.assertRaises(ValueError):
            face(a, (120, 70, 40, 40))
