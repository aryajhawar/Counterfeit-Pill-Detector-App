"""Exercise pair handling and training without external images or pretrained weights."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from pill_recognition.models.dual_view import DualViewCNN, PILOT, VERIFIED, digest, load_classifier
from pill_recognition.models.pill_cnn import PillCNN
from pill_recognition.scripts import screen_dual_view
from pill_recognition.training import train_dual_view as trainer
from pill_recognition.training.train_authenticity import COLUMNS


class DualViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.encoder = cls.root / "encoder.pth"
        torch.save(PillCNN(pretrained=False).state_dict(), cls.encoder)
        cls.model = DualViewCNN(cls.encoder)
        cls.csv = cls.root / "manifest.csv"
        rng = np.random.default_rng(123)
        with cls.csv.open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(COLUMNS)
            for i in range(6):
                paths = [f"{i}{view}.png" for view in ("a", "b")]
                for name in paths:
                    Image.fromarray(rng.integers(0, 255, (100, 128, 3), dtype=np.uint8)).save(cls.root/name)
                writer.writerow([i, i, "example", *paths, ("genuine", "counterfeit")[i%2],
                                 "fixture", i, ("train", "val", "test")[i//2]])

    def test_shared_encoder_and_swap(self):
        model = self.model.train()
        self.assertFalse(model.encoder.training)
        self.assertFalse(any(p.requires_grad for p in model.encoder.parameters()))
        a, b = torch.randn(2, 2, 3, 64, 64)
        model.eval()
        x = model.features(a, b)
        self.assertEqual(x.shape, (2, 2, 512))
        torch.testing.assert_close(x[:, 0], model.encoder.encode(a))
        torch.testing.assert_close(x[:, 1], model.encoder.encode(b))
        torch.testing.assert_close(model(a, b), model(b, a))
        with self.assertRaises(ValueError):
            model(a, b[:1])

    def test_duplicate_rejected_across_pairs(self):
        a, b = self.root/"0a.png", self.root/"0b.png"
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            trainer.extract(self.model, [(a, b), (self.root/"1a.png", a)], self.csv)

    def test_research_checkpoint_roundtrip(self):
        state = dict(task=PILOT, dataset_sha256=digest(self.csv), encoder_sha256=digest(self.encoder),
                     threshold=0., head=self.model.head.state_dict())
        path = self.root/"pilot.pth"
        torch.save(state, path)
        model, task, threshold = load_classifier(path, self.encoder)
        with patch.object(screen_dual_view, "load_classifier", return_value=(model, task, threshold)):
            result = screen_dual_view.screen(self.root/"0a.png", self.root/"0b.png", path)
        self.assertEqual(result["authenticity"], "undetermined")
        self.assertIn(result["research_class"], ("comparison", "counterfeit"))
        with self.assertRaisesRegex(ValueError, "encoder"):
            load_classifier(path, self.csv)

    def test_verified_split_selection(self):
        # Control the features so both validation scores are separable by design.
        x = torch.zeros(6, 2, 512)
        x[1::2, :, 0] = 1
        with patch.object(trainer, "extract", return_value=(x, digest(self.csv))), \
                patch.object(trainer, "choose_threshold", wraps=trainer.choose_threshold) as choose:
            state, report = trainer.train(self.csv, self.encoder)
        self.assertEqual(state["task"], VERIFIED)
        self.assertEqual(report["test"]["groups"], 2)
        self.assertEqual(len(choose.call_args.args[0]), 2)
        self.assertEqual(report["test"]["tp"], 1)

    def test_one_class_challenge(self):
        result = trainer.metrics(np.ones(3), np.array([0., 1., -1.]), 0)
        self.assertEqual(result["missed"], 1)
        self.assertNotIn("accuracy", result)
        self.assertNotIn("specificity", result)
