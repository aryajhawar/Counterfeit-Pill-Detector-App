"""Offline checks for publication-only screening and data isolation."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from pill_recognition.models import mixed_view as mv
from pill_recognition.scripts import prepare_mixed_view as prep
from pill_recognition.training import train_mixed_view as trainer


class MixedViewTests(unittest.TestCase):
    def test_order_and_missing_views(self):
        scores = torch.tensor([3.0, 4.0, -5.0])
        owners = torch.tensor([0, 1, 0])
        expected = torch.tensor([-1.0, 4.0])
        for order in ([0, 1, 2], [2, 1, 0]):
            torch.testing.assert_close(mv.pool(scores[order], owners[order], 2), expected)
        for bad in ([0, 0, 0], [1, 1, 1]):
            with self.assertRaises(ValueError):
                mv.pool(scores, torch.tensor(bad), 2)

    def test_cached_block_matches_native_resnet(self):
        net = mv.PillCNN(pretrained=False).backbone.eval()
        x = torch.randn(2, 3, 64, 64)
        with torch.no_grad():
            z, h = mv.cache(net, x)
            torch.testing.assert_close(z.relu().mean((2, 3)), net(x))
        head = mv.MixedViewHead(rank=4)
        with torch.no_grad():
            head.classifier.weight.fill_(0.01)
        logits = head((z, h), torch.arange(2), 2)
        torch.testing.assert_close(logits, head.classifier(F.normalize(net(x), dim=1)).flatten())
        logits.sum().backward()
        self.assertGreater(head.adapter[1].weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for p in net.parameters()))

    def test_duplicate_and_source_guards(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(prep, "ROOT", Path(directory)),
        ):
            path = Path(directory) / "a.png"
            cv2.imwrite(str(path), np.zeros((224, 224, 3), np.uint8))
            r = dict(
                example="x",
                source="a",
                role="development",
                view_a=path.name,
                view_b="",
                original_a="figure",
            )
            with self.assertRaisesRegex(ValueError, "Duplicate pixels"):
                prep.audit([r, dict(r, example="y", original_a="other")])
            with self.assertRaisesRegex(ValueError, "Shared original"):
                prep.audit([r, dict(r, example="z", role="test")])
            with self.assertRaisesRegex(ValueError, "Changed source"):
                prep.ensure(dict(file=str(path), sha256="invalid"), False)

    def test_snapshot_and_trial_isolation(self):
        rows = prep.read_rows(prep.INVENTORY)
        dev, held = trainer.split(rows)
        self.assertEqual((len(dev), len(held)), (33, 29))
        self.assertFalse(set(r["source"] for r in dev) & set(r["source"] for r in held))
        self.assertFalse(any(r["evidence"] == "disputed_CF6" for r in dev + held))
        with self.assertRaises(ValueError):
            trainer.split([dict(held[0], role="development")])
        trials = prep.read_rows(prep.REPORT / "trials.csv")
        self.assertEqual(len({(r["policy"], r["rank"], r["include_study"]) for r in trials}), 20)
        self.assertTrue(all("test" not in r for r in trials))
        extended = prep.read_rows(prep.REPORT / "combined.csv")
        self.assertEqual(extended[: len(rows)], rows)
        self.assertEqual([r["role"] for r in extended[len(rows) :]], ["late_check"] * 3)

    def test_holdout_never_affects_fit(self):
        rows = [
            dict(source=s, published_label=label)
            for s in ("alfarsi", "green", "study")
            for label in ("authentic", "counterfeit")
        ]
        data = torch.randn(6, 512, 2, 2)
        features = ((data, data), torch.arange(6))
        with patch.object(trainer, "STEPS", 3):
            a = trainer.fit(rows, features, 4, False, "green")
            data[2:] = float("nan")
            for r in rows[2:]:
                r["published_label"] = "unavailable"
            b = trainer.fit(rows, features, 4, False, "green")
        torch.testing.assert_close(a.state_dict(), b.state_dict())

    def test_always_flagging_fails_controls(self):
        stats = trainer.metrics(torch.tensor([1.0, 1.0, 1.0, 0.0]), torch.ones(4))
        self.assertEqual(stats["accuracy"], 0.75)
        self.assertEqual(stats["balanced_accuracy"], 0.5)
        self.assertIsNone(trainer.metrics(torch.ones(2), torch.ones(2))["balanced_accuracy"])
