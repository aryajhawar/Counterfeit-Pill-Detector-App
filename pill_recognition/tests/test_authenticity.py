"""Use synthetic tensors to test mechanics, never to estimate counterfeit performance."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from PIL import Image

from pill_recognition.models.authenticity import (
    AUTH_TASK, VISUAL_TASK, BinaryHead, authenticity_decision, load_head, visual_decision,
)
from pill_recognition.scripts import screen_pill as cli
from pill_recognition.training import train_authenticity as trainer
from pill_recognition.training.pill_photos import prepare_pair
from pill_recognition.training.screen_features import measurements


class ScreeningTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        self.manifest = self.base / "records.csv"
        self.frame = pd.DataFrame([
            (f"s{i}", f"lot{i}", "p", f"{i}a.png", f"{i}b.png", label,
             "fixture", f"record{i}", split)
            for i, (label, split) in enumerate((label, split)
                for split in trainer.SPLITS for label in trainer.LABELS)
        ], columns=trainer.COLUMNS)
        self.limits = {"min_gap": .1, "max_discrepancy": 1.}

    def test_swap_symmetry(self):
        q, g = torch.randn(1, 2, 896), torch.randn(1, 3, 2, 896)
        shape = (1, 3, 2, 2)
        fields = [torch.randn(*shape, 16), torch.randn(*shape), torch.rand(*shape), torch.rand(*shape, 4)]
        actual = measurements(q, g, *fields)
        self.assertEqual(actual.shape, (1, 3, 50))
        torch.testing.assert_close(actual, measurements(q.flip(1), g, *(t.flip(2) for t in fields)))
        torch.testing.assert_close(actual, measurements(q, g.flip(2), *(t.flip(3) for t in fields)))

    def test_decisions(self):
        self.assertEqual(visual_decision("a", .1, 0, self.limits)[0], "inconclusive")
        self.assertEqual(visual_decision("a", .2, 0, self.limits, "b")[0], "review")
        self.assertEqual(visual_decision("a", .2, 1, self.limits)[0], "review")
        self.assertEqual(authenticity_decision("review", -.4, 0), "undetermined")
        self.assertEqual(authenticity_decision("inconclusive", 3, 0), "undetermined")
        self.assertEqual(authenticity_decision("review", .4, 0), "counterfeit")
        with self.assertRaises(ValueError):
            trainer.choose_threshold([0, 1], [0, 0])

    def test_manifest_rejection(self):
        for col, value in [("sample_id", "s0"), ("group_id", "lot0"),
                           ("verification_id", "record0"), ("verification_source", ""),
                           ("label", "reference"), ("label", "counterfeit"), ("split", "extra")]:
            with self.subTest(column=col, value=value):
                frame = self.frame.copy()
                frame.loc[2, col] = value
                frame.to_csv(self.manifest, index=False)
                with self.assertRaises(ValueError):
                    trainer.read_manifest(self.manifest)
        self.manifest.write_text("pilltype_id,front_path,back_path\np,a,b\n")
        with self.assertRaisesRegex(ValueError, "Missing columns"):
            trainer.read_manifest(self.manifest)

    def photos(self):
        rng = np.random.default_rng(0)
        paths = self.base/"a.png", self.base/"b.png"
        for path in paths:
            Image.fromarray(rng.integers(0, 256, (120, 170, 3), dtype=np.uint8)).save(path)
        return paths

    def test_photos(self):
        front, back = self.photos()
        seen = set()
        a, b = prepare_pair(front, back, self.base, seen)
        with Image.open(a) as im:
            self.assertEqual(im.size, (224, 224))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            prepare_pair(a, b, self.base, seen)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            prepare_pair(front, front, self.base, set())
        Image.new("RGB", (224, 224), "white").save(back)
        with self.assertRaisesRegex(ValueError, "detail"):
            prepare_pair(front, back, self.base, set())

    def test_classifier_roundtrip_and_abstention(self):
        visual = self.base/"visual.pth"
        auth = self.base/"auth.pth"
        self.frame.to_csv(self.manifest, index=False)
        model = BinaryHead(2)
        torch.nn.init.zeros_(model.linear.weight)
        torch.nn.init.zeros_(model.linear.bias)
        torch.save(dict(state=model.state_dict(), task=VISUAL_TASK, depends={}, limits=self.limits), visual)
        with self.assertRaises(ValueError):
            load_head(visual, AUTH_TASK, {}, 2)
        with self.assertRaises(ValueError):
            load_head(visual, VISUAL_TASK, {"changed": "yes"}, 2)
        ids, gaps = np.array([["p", "q"]]*6), np.full(6, .5)
        x = torch.zeros(6, 2, 2)
        x[1::2, 0, 0] = 1.
        with patch.object(trainer, "VISUAL", visual), patch.object(trainer, "fingerprint", return_value={}), \
                patch.object(trainer, "extract_pairs", return_value=(ids, gaps, x)):
            report = json.loads(trainer.train(self.manifest, auth, 1))
        self.assertEqual(report["test"]["n"], 2)
        self.assertEqual(report["test"]["coverage"], 1.)
        photos = self.photos()
        (self.base/"reference_gallery.csv").write_text("pilltype_id\np\nq\n")
        with patch.object(cli, "VISUAL", visual), patch.object(cli, "DATA", self.base), \
                patch.object(cli, "fingerprint", return_value={}), patch.object(cli, "unlabeled") as predict:
            predict.return_value = ids[:1], gaps[:1], x[:1]
            self.assertEqual(cli.screen(*photos)["authenticity_prediction"], "undetermined")
            self.assertEqual(cli.screen(*photos, claim="unknown")["visual_screen"], "inconclusive")
            self.assertEqual(cli.screen(*photos, auth_checkpoint=auth)["authenticity_prediction"], "genuine")
            predict.return_value = ids[:1], gaps[:1], x[1:2]
            self.assertEqual(cli.screen(*photos, auth_checkpoint=auth)["authenticity_prediction"], "counterfeit")
