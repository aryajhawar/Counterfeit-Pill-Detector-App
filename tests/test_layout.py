"""Compatibility checks that run without datasets or trained checkpoints."""
from importlib.util import find_spec
from pathlib import Path
import unittest

from package_analysis import dataset
from package_analysis.scripts import index_roboflow
from package_analysis.training import train_screen
from pill_recognition.training import v7_features
from screening import fit


class LayoutTests(unittest.TestCase):
    def test_legacy_modules_use_the_same_source(self):
        for former, current in [
            ("training.train_pill_v5", "pill_recognition.training.train_pill_v5"),
            ("scripts.screen_pill", "pill_recognition.scripts.screen_pill"),
            ("data.pill_dataset", "pill_recognition.data.pill_dataset"),
            ("scripts.index_roboflow", "package_analysis.scripts.index_roboflow"),
            ("scripts.compare_ocr", "package_analysis.scripts.compare_ocr"),
            ("package_analysis.train_screen", "package_analysis.training.train_screen"),
            ("package_analysis.packaging_cnn", "package_analysis.models.packaging_cnn"),
        ]:
            with self.subTest(former=former):
                self.assertTrue(Path(find_spec(former).origin).samefile(find_spec(current).origin))

    def test_separate_storage(self):
        repo = Path(__file__).resolve().parents[1]
        self.assertEqual(v7_features.ROOT, repo / "pill_recognition")
        self.assertEqual(v7_features.DATA, fit.DATA)
        self.assertEqual(fit.V5, v7_features.ENCODER)
        self.assertEqual(dataset.DATA, repo / "package_analysis/data")
        self.assertEqual(train_screen.ROOT, fit.PACKAGE)
        for path in (train_screen.ARCHIVE, train_screen.PHOTOS, index_roboflow.RAW, index_roboflow.OUT):
            self.assertTrue(path.is_relative_to(dataset.DATA))
            self.assertFalse(path.is_relative_to(v7_features.ROOT))
