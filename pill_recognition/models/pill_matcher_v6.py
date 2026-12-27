"""Two-stage matching for the black-padded ePillID crops used by PillCNN."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Scale:
    size: int
    half_width: int
    half_height: int
    search_radius: int
    blur: tuple[float, float]
    contrast_radius: float
    noise_floor: float
    mask_limit: float
    query_sizes: tuple[int, ...]


# A compact map captures the overall imprint, a larger one resolves fine strokes.
COARSE = Scale(64, 24, 22, 29, (0.52, 2), 2, 1, 1.14,
               (58, 62, 66, 70, 74, 78, 82, 86, 90, 94, 98, 104, 110, 118, 128))
FINE = Scale(96, 35, 33, 44, (0.8, 2.9), 4, 1.5, 1.16,
             (88, 96, 104, 112, 120, 128, 136, 146, 156, 168, 182))


def _blur(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), sigma)


def _gradients(image, size, scale):
    pixels = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    detail = _blur(pixels, scale.blur[0]) - _blur(pixels, scale.blur[1])
    contrast = _blur(detail * detail, scale.contrast_radius)
    detail /= np.sqrt(contrast + scale.noise_floor)
    return [cv2.Sobel(detail, -1, dx, 1 - dx, ksize=3) for dx in (1, 0)]


def _reference_maps(image, ratio, scale):
    # Keep the central ellipse and suppress the outer rim and background.
    mid = scale.size // 2
    w = scale.half_width
    h = max(4, int(scale.half_height * ratio))
    y, x = np.mgrid[-h:h, -w:w]
    mask = ((x + .5) / w)**2 + ((y + .5) / h)**2 < scale.mask_limit

    basis = []
    for gradient in _gradients(image, scale.size, scale):
        patch = gradient[mid-h:mid+h, mid-w:mid+w]
        patch = (patch - patch[mask].mean()) * mask
        # Orthonormalize so the two correlations measure independent directions.
        if basis:
            patch -= basis[0] * (basis[0] * patch).sum()
        basis.append(patch / (np.linalg.norm(patch) + 1e-5))
    return basis


def _query_maps(image, ratio, scale):
    maps = []
    radius = scale.search_radius
    for size in scale.query_sizes:
        y, x = np.mgrid[:size, :size]
        center = size // 2
        dx = (x + .5 - center) / (.4 * size)
        dy = (y + .5 - center) / (.4 * size * ratio)
        mask = dx**2 + dy**2 < 1.15
        crop = slice(center - radius, center + radius)
        maps.append([(g * mask)[crop, crop].copy() for g in _gradients(image, size, scale)])
    return maps


@dataclass
class Face:
    ratio: float
    vertical: bool
    color: np.ndarray
    coarse: list
    fine: list


def _extent(image):
    # Some dark, narrow pills have no rows above the usual padding threshold.
    # Fall back to a relative cutoff without dropping any gallery candidates.
    axes = ((1, 2), (0, 2)) if image.ndim == 3 else (1, 0)
    lengths = []
    for axis in axes:
        profile = image.mean(axis)
        cutoff = min(8, profile.max() / 2)
        lengths.append(np.count_nonzero(profile > cutoff))
    return lengths


def describe(path: Path, reference: bool) -> Face:
    """Extract features from an image alone. No ID or label enters the matcher."""
    image = cv2.imread(str(path))
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None or gray is None:
        raise ValueError(f"Cannot read image {path}")
    if gray.shape != (224, 224):
        raise ValueError(f"Expected a 224 x 224 ePillID crop at {path}")
    height, width = _extent(image)
    if min(height, width) == 0:
        raise ValueError(f"Empty pill image at {path}")
    if height > width:
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    # Normalize each half separately for two-color capsules and exposure changes.
    halves = image[106:118, 54:170:2].astype(np.float32).mean(0).reshape(2, 29, 3).mean(1)
    color = (halves / np.maximum(halves.mean(1, keepdims=True), 1)).mean(0)
    ratio = min(height, width) / max(height, width)
    h, w = _extent(gray)
    if min(h, w) == 0:
        raise ValueError(f"Empty grayscale image at {path}")
    if h > w:
        gray = cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)
    gray = gray.astype(np.float32)
    build = _reference_maps if reference else _query_maps
    aspect = min(h, w) / max(h, w)
    return Face(ratio, h > w, color, build(gray, aspect, COARSE), build(gray, aspect, FINE))


# Cache only small reference templates. Query search maps are released per pair.
@lru_cache(maxsize=1024)
def reference_face(path):
    return describe(path, True)


def _correlation(query_maps, basis, vertical, round_pill):
    """Search translations, scales and quarter turns for the strongest imprint."""
    peaks, background = [], []
    for turn in ((0, 2, 1, 3) if round_pill else (0, 2)):
        axis = int(vertical) ^ (turn % 2)
        u, v = [np.ascontiguousarray(np.rot90(m, turn)) for m in basis]
        responses = []
        for gradients in query_maps:
            # Project onto both reference directions to tolerate lighting changes.
            a = cv2.matchTemplate(gradients[axis], u, cv2.TM_CCORR_NORMED)
            b = cv2.matchTemplate(gradients[axis], v, cv2.TM_CCORR_NORMED)
            responses.append(a * a + b * b)
        responses = np.stack(responses)
        peaks.append(np.sqrt(responses.max()))
        background.append(np.sqrt(responses.mean()))
    return max(peaks), np.mean(background)


def detail_score(query: Face, ref: Face) -> float:
    orientation = (ref.vertical, ref.ratio > .82)
    coarse, background = _correlation(query.coarse, ref.coarse, *orientation)
    fine, _ = _correlation(query.fine, ref.fine, *orientation)
    imprint = (coarse + fine) / 2 - background
    shape_gap = abs(query.ratio - ref.ratio)
    color_gap = np.abs(query.color - ref.color).mean()
    return .6 * imprint - .2 * shape_gap - .1 * color_gap


def pair_scores(scores):
    """Best one-to-one assignment, independent of which side was presented first."""
    aligned = scores[..., 0, 0] + scores[..., 1, 1]
    swapped = scores[..., 0, 1] + scores[..., 1, 0]
    return np.maximum(aligned, swapped) * .5


class PillMatcherV6:
    """Rerank the nearest V5 gallery pairs with local evidence from both faces."""

    def __init__(self, embeddings, paths, shortlist=12):
        if len(embeddings) != len(paths) or not len(paths) or shortlist < 1:
            raise ValueError("Provide matching gallery embeddings and paths and a positive shortlist")
        self.gallery = embeddings
        self.paths = paths
        self.k = min(shortlist, len(paths))
        # Downweight references that look similar to the entire gallery.
        self.bias = .1 * (embeddings @ embeddings.mean(axis=(0, 1)))

    def rank(self, query_embedding, query_paths):
        similarities = query_embedding @ self.gallery.transpose(0, 2, 1)
        baseline = np.argsort(-pair_scores(similarities), kind="stable")
        candidates = baseline[:self.k]
        scores = similarities[candidates] - self.bias[candidates, None, :]
        query = [describe(p, False) for p in query_paths]
        for i, index in enumerate(candidates):
            refs = [reference_face(p) for p in self.paths[index]]
            for a, face in enumerate(query):
                for b, ref in enumerate(refs):
                    scores[i, a, b] += detail_score(face, ref)
        ranked = baseline.copy()
        ranked[:self.k] = candidates[np.argsort(-pair_scores(scores), kind="stable")]
        return baseline, ranked
