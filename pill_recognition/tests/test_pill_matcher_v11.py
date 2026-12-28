import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from pill_recognition.models.local_v11 import align
from pill_recognition.models.pill_matcher_v11 import LookalikeMatcher, ranking_loss
from pill_recognition.training.v11_features import mine, density
from pill_recognition.training.v11_labels import verified, reader
from pill_recognition.models.imprint_ocr_v8 import CharacterDetector


class LookalikeTests(unittest.TestCase):
    def test_reference_mining_excludes_already_selected_ids(self):
        refs = np.array([[[1., 0], [0, 1]], [[1., 0], [0, 1]], [[0, .9], [.9, 0]],
                         [[.6, .6], [.6, .6]], [[-1., 0], [0, -1]]])
        current = np.array([[0, 1], [0, 2]])
        result = mine(refs, current)
        np.testing.assert_array_equal(result, [[0, 1, 2, 3], [0, 2, 1, 3]])
        with self.assertRaises(ValueError):
            mine(refs, current, count=4)

    def test_density_excludes_self_and_respects_face_swaps(self):
        refs = np.array([[[1., 0], [0, 1]], [[.2, 0], [0, .2]], [[0, .8], [.8, 0]]])
        ids = np.array([[0, 2], [0, 1]])
        np.testing.assert_allclose(density(refs, ids, 1), [[.8, .8], [.8, .2]])
        np.testing.assert_allclose(density(refs, ids, 2), density(refs[:, ::-1], ids, 2))
        with self.assertRaises(ValueError):
            density(refs, ids, 3)

    def test_reader_adaptation_on_synthetic_tensors(self):
        torch.manual_seed(3)
        state = CharacterDetector().state_dict()
        with patch("pill_recognition.training.v11_labels.torch.load", return_value={"model": state}), \
             patch("pill_recognition.training.v11_labels.RealWords") as words:
            words.return_value.batch.return_value = (
                torch.rand(1, 1, 64, 64), torch.ones(1, 16, 16, dtype=torch.long))
            result = reader([{}])
            self.assertTrue(torch.equal(result.net[0][0].weight, state["net.0.0.weight"]))
            self.assertFalse(torch.equal(result.net[-1].bias, state[f"net.{len(result.net)-1}.bias"]))
            self.assertFalse(result.training)

    def test_spatial_alignment_separates_characters(self):
        refs = np.zeros((4, 100, 16, 16), dtype=np.uint8)
        refs[0, 72, 6:10, 5:7] = 255
        refs[2, 71] = refs[0, 72]
        query = np.zeros((2, 4, 100, 16, 16), dtype=np.uint8)
        query[0, 2] = refs[0]
        x = align(query, refs, np.array([[0, 1]]), 1)
        self.assertEqual(x.shape, (1, 2, 2, 2, 12, 12, 12))
        self.assertTrue(np.isfinite(x).all())
        self.assertGreater(x[0, 0, 0, 0, 6].mean(), .5)
        self.assertEqual(x[0, 1, 0, 0, 6].mean(), 0)

    def test_comparison_symmetry_and_gradients(self):
        torch.manual_seed(49)
        model = LookalikeMatcher().eval()
        x = torch.rand(3, 7, 2, 2, 12, 12, 12)
        scores, sides = model(x)
        for axis in (2, 3):
            torch.testing.assert_close(model(x.flip(axis))[0], scores)
        torch.testing.assert_close(model(x.flip(1))[0], scores.flip(1))
        ranking_loss(scores, sides).backward()
        for block in (model.local, model.rival, model.face):
            grad = block[0].weight.grad
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0)

    def test_requires_attributed_training_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path/"train.csv").write_text("resolved_path\na.jpg\n")
            (path/"train_reference.csv").write_text("resolved_path\nb.jpg\n")
            labels = path/"labels.csv"
            header = ("resolved_path,text,center_x_pct,center_y_pct,spacing_pct,height_pct,"
                      "ccw_turns,reviewer,verified\n")
            with patch("pill_recognition.training.v11_labels.DATA", path):
                labels.write_text(header + "a.jpg,ABC,50,50,20,10,0,,pending\nb.jpg,A,50,50,5,9,0,test,yes\n")
                self.assertEqual([r["text"] for r in verified(labels)], ["A"])
                for row in ("a.jpg,A,50,50,5,9,0,,yes", "other.jpg,A,50,50,5,9,0,test,yes",
                            "b.jpg,?,50,50,5,9,0,test,yes", "a.jpg,B,50,50,5,0,0,test,yes"):
                    labels.write_text(header + row + "\n")
                    with self.assertRaises(ValueError):
                        verified(labels)
