import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from scripts.index_roboflow import index, unpack


class InventoryTests(unittest.TestCase):
    def test_repeated_file_keeps_both_labels_and_split_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("train", "valid", "test"):
                directory = root / split
                directory.mkdir()
                Image.new("RGB", (10, 10)).save(directory/"a.jpg")
                coco = dict(images=[dict(id=1, file_name="a.jpg", width=10, height=10)],
                            categories=[dict(id=1, name="authentic"), dict(id=2, name="counterfeit")],
                            annotations=[dict(id=i, category_id=i, image_id=1, bbox=[0,0,5,5])
                                         for i in (1, 2)])
                (directory/"_annotations.coco.json").write_text(json.dumps(coco))
            summary = index(root, root/"out")
            self.assertEqual(summary["images"], 3)
            self.assertEqual(summary["files_in_multiple_splits"], 1)
            self.assertEqual(summary["redundant_copies"], 2)
            self.assertEqual(summary["mixed_images"], 3)
            self.assertEqual(summary["boxes"], {"authentic": 3, "counterfeit": 3})

    def test_unsafe_archive_path_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with ZipFile(root/"sample.zip", "w") as archive:
                archive.writestr("../escape.jpg", b"fake")
            with self.assertRaises(ValueError):
                unpack(root/"sample.zip", root/"raw")
            self.assertFalse((root/"escape.jpg").exists())
