import csv
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from package_analysis import cli, ocr
from package_analysis.dataset import build_manifest, sample_images
from package_analysis.image_processing import preprocess_to_file, save_image


class PackagingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.raw = self.root / "raw"
        self.raw.mkdir()
        self.image = self.raw / "label.JPG"
        self.output = self.root / "processed/label.jpg"
        self.manifest = self.root / "manifest.csv"
        self.frame = np.full((100, 300, 3), 210, dtype=np.uint8)
        save_image(self.image, self.frame)
        self.addCleanup(ocr.get_reader.cache_clear)

    def test_preprocess_creates_directories_and_preserves_source(self):
        original = self.image.read_bytes()
        preprocess_to_file(self.image, self.output)
        self.assertEqual(cv2.imread(str(self.output), cv2.IMREAD_UNCHANGED).shape, (400, 1200))
        with self.assertRaises(ValueError):
            preprocess_to_file(self.image, self.image)
        self.assertEqual(self.image.read_bytes(), original)

    def test_both_commands_stop_on_failed_write(self):
        args = ["demo", "--image", str(self.image), "--output", str(self.output)]
        for fn in (cli.compare, cli.preprocess):
            captured = io.StringIO()
            with patch.object(sys, "argv", args), patch("cv2.imwrite", return_value=False), \
                    patch.object(cli, "extract_text") as read, redirect_stdout(captured):
                with self.assertRaises(OSError):
                    fn()
                read.assert_not_called()
                self.assertNotIn("Saved", captured.getvalue())

    def test_sample_skips_bad_jpeg_and_refills(self):
        (self.raw / "bad.jpg").write_bytes(b"invalid")
        err = io.StringIO()
        with redirect_stderr(err), redirect_stdout(io.StringIO()):
            samples = sample_images(self.raw, self.root / "samples")
        self.assertIn("bad.jpg", err.getvalue())
        self.assertEqual([p.name for p in samples], ["sample_1.jpg"])
        self.assertTrue(samples[0].is_file())

    def test_missing_empty_and_unreadable_inputs_keep_old_csv(self):
        self.manifest.write_text("existing")
        folder = self.root / "input"
        with self.assertRaises(FileNotFoundError):
            build_manifest(folder, self.manifest)
        folder.mkdir()
        with self.assertRaises(ValueError):
            build_manifest(folder, self.manifest)
        (folder / "bad.jpg").write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            build_manifest(folder, self.manifest)
        self.assertEqual(self.manifest.read_text(), "existing")

    def test_interrupted_manifest_write_is_atomic(self):
        self.manifest.write_text("existing")
        with patch("cv2.imread", side_effect=OSError("read failed")):
            with self.assertRaises(OSError):
                build_manifest(self.raw, self.manifest)
        self.assertEqual(self.manifest.read_text(), "existing")
        self.assertEqual(set(self.root.iterdir()), {self.raw, self.manifest})

    def test_mixed_manifest_reports_dimensions_and_unreadable_file(self):
        (self.raw / "bad.jpeg").write_bytes(b"invalid")
        with redirect_stdout(io.StringIO()):
            build_manifest(self.raw, self.manifest)
        with self.manifest.open() as stream:
            bad, good = csv.DictReader(stream)
        self.assertEqual((bad["filename"], bad["readable"]), ("bad.jpeg", "False"))
        self.assertEqual((good["width"], good["height"], good["readable"]), ("300", "100", "True"))

    def test_brand_manifest_preserves_camera_metadata(self):
        self.image.rename(self.raw / "IMG_20210831_130059.jpg")
        with redirect_stdout(io.StringIO()):
            build_manifest(self.raw, self.manifest)
        with self.manifest.open() as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(row["filename_type"], "img_timestamp")
        self.assertEqual(row["capture_datetime"], "2021-08-31 13:00:59")
        self.assertEqual(float(row["file_size_kb"]), round(int(row["file_size_bytes"]) / 1024, 2))

    def test_ocr_is_lazy_and_reader_reused(self):
        module = Mock()
        module.Reader.return_value.readtext.return_value = [([1, 2], "LOT", .97)]
        with patch.dict(sys.modules, easyocr=module):
            for _ in range(2):
                self.assertEqual(ocr.extract_text(self.image),
                                 [{"text": "LOT", "confidence": .97, "bounding_box": [1, 2]}])
            module.Reader.assert_called_once()

    def test_missing_ocr_dependency_has_install_instructions(self):
        with patch.dict(sys.modules, easyocr=None):
            with self.assertRaisesRegex(RuntimeError, "requirements.txt"):
                ocr.extract_text(self.image)

    @unittest.skipUnless(os.getenv("RUN_EASYOCR") == "1", "opt in to model download")
    def test_real_ocr_before_and_after_preprocessing(self):
        frame = np.full((260, 850, 3), 255, np.uint8)
        cv2.putText(frame, "LOT 12345", (50, 160), cv2.FONT_HERSHEY_SIMPLEX,
                    3, (0, 0, 0), 6, cv2.LINE_AA)
        save_image(self.image, frame)
        preprocess_to_file(self.image, self.output)
        for path in (self.image, self.output):
            text = "".join(item["text"] for item in ocr.extract_text(path))
            self.assertEqual(text.replace(" ", "").upper(), "LOT12345")
