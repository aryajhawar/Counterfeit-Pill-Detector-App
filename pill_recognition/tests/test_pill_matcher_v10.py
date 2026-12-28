import unittest

import numpy as np
import torch

from pill_recognition.models.align_v10 import CHANNELS, STATS, SIDE, align
from pill_recognition.models.pill_matcher_v10 import StrokeMatcher, objective, prior_scores, rerank
from pill_recognition.training.train_pill_v10 import combine, score, support, validation


class StrokeTests(unittest.TestCase):
    def test_local_alignment(self):
        # Only one orientation contains the right character, with a slight shift.
        refs = np.zeros((4, 36, 24, 24), dtype=np.uint8)
        refs[0, 7, 8:14, 10:12] = 240
        refs[2, 2] = refs[0, 7]
        query = np.zeros((2, 4, 36, 24, 24), dtype=np.uint8)
        query[0, 2] = np.roll(refs[0], 2, axis=-1)
        features = align(query, refs, np.array([[0, 1]]), workers=1)
        self.assertEqual(features.shape, (1, 2, 2, 2, STATS+CHANNELS*SIDE**2))
        self.assertTrue(np.isfinite(features).all())
        self.assertGreater(features[0, 0, 0, 0, 0], .5)
        self.assertEqual(features[0, 1, 0, 0, 0], 0)
        self.assertFalse(features[0, :, 1, :, 0].any())

    def test_trainable_and_symmetric(self):
        torch.manual_seed(310)
        x = torch.rand(3, 5, 2, 2, 2, STATS+CHANNELS*SIDE**2)
        v = torch.rand(3, 5, 2, 2)
        model = StrokeMatcher()
        model.calibrate(x)
        logits = model(x)
        self.assertEqual(logits.shape, v.shape)
        objective(logits, v).backward()
        grad = model.spatial[0].weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(), 0)
        baseline = score(model, x, v)
        for axis in (2, 3, 4):
            visual = v if axis == 4 else v.flip(axis)
            np.testing.assert_allclose(score(model, x.flip(axis), visual), baseline, atol=2e-6)
            np.testing.assert_allclose(support(x.flip(axis), visual), support(x, v), atol=2e-6)
        np.testing.assert_allclose(score(model, x.flip(1), v.flip(1)), baseline[:, ::-1], atol=2e-6)

    def test_baseline_and_stable_tail(self):
        head = np.array([[3, 4, 2, 7, 6], [7, 1, 3, 4, 5]])
        scores = np.array([[.8, .7, .65], [.8, .72, .5]])
        base = prior_scores(scores, np.array([-.4, 0.]))
        final = combine(base, scores, scores, scores, 0., 0., 0.)
        np.testing.assert_array_equal(rerank(head, final), [[4, 3, 2, 7, 6], head[1]])
        final[:, 2] += 2.
        np.testing.assert_array_equal(rerank(head, final), [[2, 4, 3, 7, 6], [3, 7, 1, 4, 5]])
        hits = head[:, :3] == np.array([[2], [5]])
        self.assertEqual(validation(final, hits)[0], 1)
        final[0, 0] = np.nan
        with self.assertRaises(ValueError):
            rerank(head, final)
