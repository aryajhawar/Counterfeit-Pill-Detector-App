"""Controlled OCR and retrieval checks without the dataset or checkpoints."""
import unittest

import numpy as np
import torch

from pill_recognition.models.imprint_ocr_v8 import CharacterDetector, ALPHABET, normalize_imprint
from pill_recognition.models.read_imprints_v8 import decode, GRID
from pill_recognition.models.pill_matcher_v8 import compare_text, combine, retrieve_extra
from pill_recognition.scripts.evaluate_pill_v8 import rerank


def text_map(text):
    maps = np.zeros((len(ALPHABET), GRID, GRID), np.uint8)
    for i, char in enumerate(text):
        x = 4 + 5 * i
        maps[ALPHABET.index(char), 10:13, x:x+2] = 255
    return maps


class CharacterTests(unittest.TestCase):
    def test_detector_output(self):
        x = normalize_imprint(np.full((64, 64), 128, np.uint8))
        self.assertTrue(np.isfinite(x).all())
        out = CharacterDetector().eval()(torch.from_numpy(x)[None, None])
        self.assertEqual(tuple(out.shape), (1, 37, 16, 16))

    def test_repeated_digits_and_blank(self):
        self.assertEqual(decode(text_map("A772"))[0], "A772")
        self.assertEqual(decode(text_map(""))[0], "")

    def test_one_digit_difference_rotation_and_swapped_side(self):
        # Only the third query orientation has a reading.
        query = np.zeros((2, 4, len(ALPHABET), GRID, GRID), np.uint8)
        query[1, 2] = text_map("7442")
        refs = np.stack([text_map(x) for x in ("7443", "", "7442", "")])
        evidence, rotations = compare_text(query, refs, np.array([[0, 1]]), 1)
        self.assertEqual(rotations[0, 1, 1, 0], 2)
        self.assertEqual(evidence[0, 0, 0, 1], 0.)
        paired, swapped = combine(np.zeros_like(evidence), evidence)
        self.assertTrue(swapped[0, 1])
        self.assertGreater(paired[0, 1], paired[0, 0])

    def test_extra_candidates_and_preserved_tail(self):
        original = np.array([[3, 1, 0, 4, 2]])
        query = np.zeros((2, 4, len(ALPHABET), GRID, GRID), np.uint8)
        query[0, 0] = text_map("123")
        refs = np.stack([text_map(x) for x in ("", "", "", "", "123", "", "123", "", "", "")])
        candidates = original[:, :2]
        extra = retrieve_extra(query, refs, np.zeros((1, 2, 512)), np.zeros((5, 2, 512)),
                               candidates, count=1)
        self.assertEqual(extra.tolist(), [[2]])
        result = rerank(original, np.column_stack([candidates, extra]), np.array([[1., 2., 3.]]))
        self.assertEqual(result.tolist(), [[2, 1, 3, 0, 4]])


if __name__ == "__main__":
    unittest.main()
