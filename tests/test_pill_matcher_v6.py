"""Small synthetic checks. No dataset or checkpoint required."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from pill_recognition.models.pill_matcher_v6 import PillMatcherV6, describe, detail_score, pair_scores
from pill_recognition.scripts.evaluate_pill_v6 import gallery_index


class GalleryTests(unittest.TestCase):
    def setUp(self):
        self.gallery = pd.DataFrame({
            "pilltype_id": ["B", "A", "A", "B"],
            "is_front": [False, True, False, True],
            "is_ref": [True] * 4,
        })

    def test_row_order_is_irrelevant(self):
        labels, rows = gallery_index(self.gallery)
        self.assertEqual(labels.tolist(), ["A", "B"])
        self.assertEqual(rows.tolist(), [[1, 2], [3, 0]])

    def test_incomplete_duplicate_or_consumer_gallery_fails(self):
        for invalid in (self.gallery.iloc[1:], pd.concat([self.gallery, self.gallery]),
                        self.gallery.assign(is_ref=False)):
            with self.assertRaises(ValueError):
                gallery_index(invalid)


class MatcherTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.paths = []
        for label in ("37", "X", "blank", "dark"):
            path = Path(temp.name) / f"{label}.png"
            image = np.zeros((224, 224), np.uint8)
            cv2.circle(image, (112, 112), 100, 5 if label == "dark" else 200, -1)
            if label in ("37", "X"):
                cv2.putText(image, label, (58, 135), cv2.FONT_HERSHEY_SIMPLEX, 2.5, 40, 6)
            cv2.imwrite(str(path), image)
            self.paths.append(path)

    def test_reusing_one_reference_side_is_disallowed(self):
        scores = np.array([[[1., 0.], [.9, .2]], [[0., 1.], [1., 0.]]])
        np.testing.assert_allclose(pair_scores(scores), [.6, 1.])

    def test_low_contrast_and_blank_images_are_finite(self):
        for path in self.paths[2:]:
            self.assertTrue(np.isfinite(detail_score(describe(path, False), describe(path, True))))

    def test_details_break_tie_and_sides_can_swap(self):
        digits, letter, blank, dark = self.paths
        paths = [(blank, dark), (digits, letter), (letter, letter)]
        query = np.eye(2, dtype=np.float32)
        matcher = PillMatcherV6(np.stack([query] * 3), paths, shortlist=2)
        before, after = matcher.rank(query, (digits, letter))
        _, reversed_order = matcher.rank(query[::-1], (letter, digits))
        self.assertEqual(before.tolist(), [0, 1, 2])
        self.assertEqual(after.tolist(), [1, 0, 2])
        np.testing.assert_array_equal(after, reversed_order)


if __name__ == "__main__":
    unittest.main()
