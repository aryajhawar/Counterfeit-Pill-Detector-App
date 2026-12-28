import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from pill_recognition.models.claim_check import ClaimVerifier
from pill_recognition.scripts.evaluate_claim_check import controlled_claims, metrics, rerank
from pill_recognition.scripts.check_pill import check


class ClaimTests(unittest.TestCase):
    def test_symmetric_and_trainable(self):
        torch.manual_seed(37)
        model = ClaimVerifier().eval()
        x = torch.randn(2, 3, 2, 2, 16)
        patches = torch.randn(2, 3, 2, 2, 4096)
        model.calibrate(x)
        y = model(x, patches)
        self.assertEqual(y.shape, (2, 3))
        for axis in (2, 3):
            torch.testing.assert_close(y, model(x.flip(axis), patches.flip(axis)))
        torch.testing.assert_close(y.flip(1), model(x.flip(1), patches.flip(1)))
        y.sum().backward()
        self.assertGreater(model.conv[0].weight.grad.abs().sum().item(), 0)

    def test_control_generation(self):
        data = SimpleNamespace(targets=np.array([1, 2, 1]),
                               order=np.array([[1, 0, 2], [0, 1, 2], [2, 0, 1]]))
        claims = controlled_claims(data)
        for negative in claims.values():
            self.assertTrue((negative != data.targets).all())
        np.testing.assert_array_equal(claims["catalog_lookalike"], [0, 0, 2])
        np.testing.assert_array_equal(claims["lookalike"], [2, 1, 2])
        stats = metrics(np.array([1, 2, 2]), data.targets, claims["lookalike"])
        self.assertAlmostEqual(stats["accuracy"], 4/6)
        with self.assertRaises(ValueError):
            metrics(data.targets, data.targets, data.targets)

    def test_margin_and_unknown_claim(self):
        head = np.array([[11, 12, 13], [14, 15, 16]])
        updated = rerank(head, np.array([-1., 0.]))
        np.testing.assert_array_equal(updated, [[12, 11, 13], [14, 15, 16]])
        with self.assertRaises(ValueError):
            rerank(head, np.array([np.nan, 0.]))
        with patch("pill_recognition.scripts.check_pill.pd.read_csv",
                   return_value=SimpleNamespace(pilltype_id=["one"])):
            self.assertEqual(check(None, None, "unknown")["result"], "inconclusive")
