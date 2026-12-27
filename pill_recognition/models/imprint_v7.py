"""Register local imprint patches before the V7 trainable verifier."""

import cv2
import numpy as np

from pill_recognition.models.pill_matcher_v6 import describe, reference_face

PATCH_SIZE = 32
CHANNELS = 4
# Peak, background, alternate rotation and best scale at two resolutions,
# followed by the shape and chromaticity differences.
LOCAL_DIM = 10


def _align(maps, basis, vertical, round_pill, return_patch):
    """Find both the best V6 registration and its signed lighting projection."""
    turns = (0, 2, 1, 3) if round_pill else (0, 2)
    peaks, background = [], []
    best = -1
    for turn in turns:
        axis = int(vertical) ^ (turn % 2)
        u, v = [np.ascontiguousarray(np.rot90(m, turn)) for m in basis]
        responses = []
        for gradients in maps:
            a = cv2.matchTemplate(gradients[axis], u, cv2.TM_CCORR_NORMED)
            b = cv2.matchTemplate(gradients[axis], v, cv2.TM_CCORR_NORMED)
            responses.append(a * a + b * b)
        responses = np.stack(responses)
        peak = np.sqrt(responses.max())
        peaks.append(peak)
        background.append(np.sqrt(responses.mean()))
        if peak > best:
            best = peak
            position = np.unravel_index(responses.argmax(), responses.shape)
            match = (u, v, axis)

    scale, y, x = position
    stats = [best, np.mean(background), sorted(peaks)[-2], scale / (len(maps) - 1)]
    if not return_patch:
        return stats, None

    u, v, axis = match
    h, w = u.shape
    dx, dy = [g[y:y+h, x:x+w] for g in maps[scale]]
    query = (dx, dy)[axis]
    # Recover the reference gradient in the direction of the query lighting.
    projected = u * np.sum(query * u) + v * np.sum(query * v)
    planes = (query, projected, cv2.magnitude(dx, dy), cv2.magnitude(u, v))
    patch = np.stack([cv2.resize(p, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_AREA)
                      for p in planes])
    patch /= np.maximum(np.sqrt(np.mean(patch**2, axis=(1, 2), keepdims=True)), 1e-6)
    return stats, np.clip(patch, -4, 4)


def imprint_features(query, ref):
    orientation = (ref.vertical, ref.ratio > .82)
    coarse, _ = _align(query.coarse, ref.coarse, *orientation, False)
    fine, patch = _align(query.fine, ref.fine, *orientation, True)
    stats = coarse + fine + [abs(query.ratio - ref.ratio), np.abs(query.color - ref.color).mean()]
    # Quantize the cache only. Training and inference use floating point.
    return np.concatenate((np.asarray(stats, np.float32), patch.ravel()))


def compare_candidates(query_paths, reference_paths):
    """No labels or side annotations are used to register a candidate."""
    query = [describe(path, False) for path in query_paths]
    result = np.empty((len(reference_paths), 2, 2, LOCAL_DIM + CHANNELS * PATCH_SIZE**2),
                      dtype=np.float16)
    for i, paths in enumerate(reference_paths):
        refs = [reference_face(path) for path in paths]
        for a, face in enumerate(query):
            for b, ref in enumerate(refs):
                result[i, a, b] = imprint_features(face, ref)
    return result
