"""Position-sensitive OCR comparisons on top of V7's two-sided visual score."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from pill_recognition.models.imprint_ocr_v8 import ALPHABET

WINDOW = 14
SEARCH = 3
ZOOMS = (14, 18, 22)


def character_features(maps):
    # Square roots turn the dot product into a soft overlap of class
    # probabilities. Preserve all 36 channels to distinguish e.g. 7442 and 7443.
    x = np.sqrt(maps.transpose(1, 2, 0).astype(np.float32) / 255.)
    return cv2.GaussianBlur(x, (3, 3), .75)


def normalize(x, floor):
    # An almost blank map should carry little evidence after normalization.
    return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + floor)


def template(maps):
    chars = character_features(maps)
    return normalize(cv2.resize(chars, (WINDOW, WINDOW)).ravel(), .5)


def search_windows(maps):
    """Allow the consumer pill to be smaller or off-center within the crop."""
    chars = character_features(maps)
    width = WINDOW + SEARCH * 2
    windows = []
    for size in ZOOMS:
        x = cv2.resize(chars, (size, size))
        margin = abs(width - size) // 2
        if size < width:
            x = np.pad(x, ((margin, margin), (margin, margin), (0, 0)))
        elif size > width:
            x = x[margin:margin+width, margin:margin+width]
        views = sliding_window_view(x, (WINDOW, WINDOW), axis=(0, 1))
        windows.append(views.transpose(0, 1, 3, 4, 2).reshape(-1, len(ALPHABET)*WINDOW**2))
    return normalize(np.concatenate(windows), 1.)


def compare_text(query_maps, reference_maps, candidate_rows, workers=3):
    """Score each query/reference side independently. Inputs contain no IDs."""
    templates = np.stack([template(x) for x in reference_maps])

    def one_side(i):
        refs = (2 * candidate_rows[i // 2, :, None] + np.arange(2)).ravel()
        views = np.stack([search_windows(turn) for turn in query_maps[i]])
        # Optimize a single translation and zoom for the entire character
        # sequence. A shared prefix alone cannot realign a different suffix.
        best = (views @ templates[refs].T).max(axis=1)
        return best.reshape(4, -1, 2)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        scores = np.stack(list(pool.map(one_side, range(len(query_maps)))))
    n, k = candidate_rows.shape
    scores = scores.reshape(n, 2, 4, k, 2).transpose(0, 3, 1, 4, 2)
    # Discount responses common across orientations, such as score lines.
    return scores.max(-1) - .45 * scores.mean(-1), scores.argmax(-1)


def combine(visual, text):
    """Return pair scores and whether the reference faces should be swapped."""
    scores = visual + text
    aligned = (scores[..., 0, 0] + scores[..., 1, 1]) * .5
    swapped = (scores[..., 0, 1] + scores[..., 1, 0]) * .5
    return np.maximum(aligned, swapped), swapped > aligned


def gallery_descriptor(maps):
    """Retain rough character location for a fast search of every reference."""
    x = np.sqrt(maps.transpose(1, 2, 0).astype(np.float32) / 255.)
    size = x.shape[0] // 4
    tiles = x.reshape(4, size, 4, size, len(ALPHABET))
    v = (.3 * tiles.max((1, 3)) + .7 * tiles.mean((1, 3))).ravel()
    return normalize(v, .5)


def retrieve_extra(query_maps, reference_maps, query_vectors, ref_vectors, candidates, count=3):
    """Take the strongest OCR matches outside the initial V5 shortlist."""
    refs = np.stack([gallery_descriptor(x) for x in reference_maps])
    queries = np.stack([gallery_descriptor(x) for views in query_maps for x in views])
    response = (queries @ refs.T).reshape(len(query_maps), 4, -1)
    orientation = response.max(1) - .4 * response.mean(1)
    visual = query_vectors[..., -512:].reshape(-1, 512) @ ref_vectors[..., -512:].reshape(-1, 512).T
    faces = (orientation + .2 * visual).reshape(len(candidates), 2, -1, 2).transpose(0, 2, 1, 3)
    scores, _ = combine(faces, 0.)
    scores[np.arange(len(scores))[:, None], candidates] = -np.inf
    k = min(count, scores.shape[1] - candidates.shape[1])
    return np.argsort(-scores, axis=1, kind="stable")[:, :k]
