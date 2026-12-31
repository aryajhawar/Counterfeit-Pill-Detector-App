import json
import unittest

import numpy as np

from pill_recognition.models.rx_match import pool
from pill_recognition.training.rx_rank import OUT
from pill_recognition.training.train_rx_rank import evaluate, score


class RxTests(unittest.TestCase):
    def test_symmetric_comparison(self):
        x = np.random.default_rng(1).normal(size=(2, 5, 2, 2, 31))
        np.testing.assert_allclose(pool(x), pool(x[:, :, ::-1]), atol=1e-6)
        np.testing.assert_allclose(pool(x), pool(x[:, :, :, ::-1]), atol=1e-6)
        self.assertEqual(pool(x).shape, (2, 5, 62))

    def test_missing_target_is_error(self):
        data = dict(labels=np.array(["missing", "B"]), names=np.array([["A", "C"], ["A", "B"]]))
        stats = evaluate(data, np.array([[4, 3], [1, 2]]))
        self.assertEqual(stats["correct"], 1)
        self.assertEqual(stats["top5"], 0.5)
        self.assertEqual(stats["shortlist"], 1)

    def test_published_head(self):
        report = json.loads((OUT / "results.json").read_text())
        model = json.loads((OUT / "selected.json").read_text())
        self.assertEqual(len(report["iterations"]), 20)
        self.assertEqual(report["selected"], model["iteration"])
        y = score(np.zeros((1, 3, 62), np.float32), np.array([[3, 1, 2]]), model)
        self.assertTrue(np.isfinite(y).all())
        self.assertEqual(y.argmax(), 0)
