"""Synthetic V7 tests. No local data or trained checkpoints required."""
import unittest

import numpy as np
import torch

from pill_recognition.models.imprint_v7 import CHANNELS, PATCH_SIZE, _align
from pill_recognition.models.pill_matcher_v6 import _correlation
from pill_recognition.models.pill_matcher_v6 import pair_scores
from pill_recognition.models.pill_matcher_v7 import PillMatcherV7, assignments, rank_loss, v6_prior
from pill_recognition.training.v7_features import Comparisons, shortlist, side_negatives


class MiningTests(unittest.TestCase):
    def test_hardest_negatives_and_no_positive_insertion_at_inference(self):
        # Reference 3 is correct but less similar than references 0 through 2.
        q = np.zeros((1, 2, 512), np.float32)
        q[0, 0, 0] = q[0, 1, 1] = 1
        gallery = q * np.array([.8, .9, .7, .5, .1])[:, None, None]
        training, _ = shortlist(q, gallery, 3, np.array([3]))
        candidates, order = shortlist(q, gallery, 3)
        self.assertEqual(training.tolist(), [[3, 1, 0]])
        self.assertEqual(candidates.tolist(), [[1, 0, 2]])
        data = Comparisons.__new__(Comparisons)
        data.order, data.candidates, data.targets = order, candidates, np.array([3])
        after = data.rerank(torch.tensor([[.3, .2, .5]]))
        self.assertEqual(after.tolist(), [[2, 1, 0, 3, 4]])
        self.assertEqual(data.ranks(after).tolist(), [4])

    def test_single_side_mining_excludes_both_faces_of_target(self):
        query = np.ones((1, 512), np.float32)
        gallery = np.zeros((3, 2, 512), np.float32)
        gallery[:, :, 0] = [[.8, .7], [.95, .99], [.1, .6]]
        result = side_negatives(query, gallery, np.array([1]), np.array([0]), 3)
        self.assertEqual(result.tolist(), [[2, 0, 5]])

    def test_v7_alignment_preserves_v6_scores(self):
        rng = np.random.default_rng(42)
        basis = [rng.normal(size=(12, 14)).astype(np.float32) for _ in range(2)]
        maps = [rng.normal(size=(2, 20, 20)).astype(np.float32) for _ in range(3)]
        for vertical in (True, False):
            stats, patch = _align(maps, basis, vertical, True, True)
            np.testing.assert_allclose(stats[:2], _correlation(maps, basis, vertical, True))
            self.assertEqual(patch.shape, (CHANNELS, PATCH_SIZE, PATCH_SIZE))
            self.assertTrue(np.isfinite(patch).all())

    def test_assignment_matches_v6(self):
        scores = torch.rand(5, 3, 2, 2)
        np.testing.assert_allclose(assignments(scores).amax(-1).numpy(), pair_scores(scores.numpy()))


class VerifierTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = PillMatcherV7()
        self.features = torch.randn(2, 3, 2, 2, 16)
        self.patches = torch.randn(2, 3, 2, 2, CHANNELS * PATCH_SIZE**2)
        self.model.calibrate(self.features)

    def test_both_branches_update(self):
        visual, context = self.model(self.features, self.patches)
        loss = rank_loss(self.features, visual, context)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for branch in (self.model.imprint, self.model.fusion):
            self.assertGreater(sum(p.grad.abs().sum().item() for p in branch.parameters()), 0.)

    def test_order_and_query_side_invariance(self):
        self.model.eval()

        def score(f, p):
            visual, context = self.model(f, p)
            return assignments(v6_prior(f) + .03 * (visual + context)).amax(-1)

        with torch.no_grad():
            expected = score(self.features, self.patches)
            swapped = score(self.features.flip(2), self.patches.flip(2))
            reordered = score(self.features.flip(1), self.patches.flip(1))
            torch.testing.assert_close(expected, swapped)
            torch.testing.assert_close(expected, reordered.flip(1))


if __name__ == "__main__":
    unittest.main()
