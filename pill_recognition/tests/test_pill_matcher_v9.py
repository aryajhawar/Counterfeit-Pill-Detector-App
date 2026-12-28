import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from pill_recognition.models.compare_v9 import HeadToHead
from pill_recognition.scripts.evaluate_pill_v9 import decide
from pill_recognition.training.train_imprint_v9 import load_annotations


class TestComparator(unittest.TestCase):
    def test_symmetry_and_gradients(self):
        torch.manual_seed(48)
        model = HeadToHead().eval()
        maps = torch.randn(3, 2, 2, 7, 14, 14, requires_grad=True)
        features = torch.randn(3, 2, 2, 8)
        model.calibrate(features)
        scores = model(maps, features)
        torch.testing.assert_close(model(maps.flip(1), features.flip(1)), -scores)
        torch.testing.assert_close(model(maps.flip(2), features.flip(2)), scores)
        scores.sum().backward()
        self.assertGreater(maps.grad.abs().sum().item(), 0)

    def test_top_two_only_and_stable_ties(self):
        order = np.array([[2, 4, 1, 3], [3, 2, 1, 4], [4, 1, 2, 3]])
        updated, _ = decide(order, np.ones(3), np.array([-4., -2., 3.]), .5)
        np.testing.assert_array_equal(updated[0], [4, 2, 1, 3])
        np.testing.assert_array_equal(updated[1:], order[1:])
        np.testing.assert_array_equal(order[0], [2, 4, 1, 3])
        with self.assertRaises(ValueError):
            decide(order, np.ones(3), np.full(3, np.nan), .5)

    def test_annotations_group_reference_and_consumer_by_id(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            header = "resolved_path,pilltype_id\n"
            (root / "train.csv").write_text(header + "a.jpg,A\nb.jpg,B\n")
            (root / "train_reference.csv").write_text(header + "ref.jpg,A\n")
            labels = root / "labels.csv"
            labels.write_text("resolved_path,text\na.jpg,12\nb.jpg,X\nref.jpg,12\n")
            with patch("pill_recognition.training.train_imprint_v9.DATA", root):
                train, held = load_annotations(labels)
                self.assertEqual([r["resolved_path"] for r in train], ["b.jpg"])
                self.assertEqual({r["resolved_path"] for r in held}, {"a.jpg", "ref.jpg"})
                labels.write_text("resolved_path,text\noutside.jpg,A\n")
                with self.assertRaisesRegex(ValueError, "outside"):
                    load_annotations(labels)


if __name__ == "__main__":
    unittest.main()
