"""Find repeated local strokes and require them to agree on a geometric transform."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import cv2
import numpy as np
from tqdm import tqdm

from pill_recognition.models.registration_v12 import read


def describe(path):
    x, aspect, _ = read(path)
    # Local contrast brings up faint embossing while limiting background texture.
    image = cv2.resize(x, (224, 224), interpolation=cv2.INTER_LINEAR)
    image = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(6, 6)).apply(image.astype(np.uint8))
    mask = np.zeros(image.shape, np.uint8)
    cv2.ellipse(mask, (112, 112), (90, max(4, int(86*aspect))), 0, 0, 360, 255, -1)
    points, vectors = cv2.SIFT_create(contrastThreshold=.018, edgeThreshold=12).detectAndCompute(image, mask)
    if not points:
        return np.empty(0, complex), np.empty(0, complex), np.empty((0, 128), np.float32)
    # Complex numbers encode 2D locations and oriented local scales.
    centers = np.array([complex(*p.pt) - (112+112j) for p in points])
    axes = np.array([p.size*np.exp(1j*np.deg2rad(p.angle)) for p in points])
    vectors = np.sqrt(vectors / np.maximum(vectors.sum(1, keepdims=True), 1))
    return centers, axes, vectors


def consistency(query, reference):
    pos, axes, desc = query
    ref, directions, templates = reference
    if min(len(desc), len(templates)) < 2:
        return np.zeros(4)
    matches = cv2.BFMatcher().knnMatch(desc, templates, k=2)
    index = np.array([p.trainIdx for p, _ in matches])
    dist = np.array([p.distance for p, _ in matches])
    ratio = dist / (np.array([q.distance for _, q in matches]) + 1e-6)
    nearest = np.argsort(dist + .35*ratio)[:60]
    top = nearest[(dist[nearest] < .68) & (ratio[nearest] < .98)]
    if not len(top):
        return np.zeros(4)
    idx = index[top]
    factor = axes[top] / directions[idx]
    shift = pos[top] - factor*ref[idx]
    # Match each reference location once. Scores discount ambiguous descriptions.
    affinity = np.clip(1-ratio[top], 0, 1)*np.exp(-3*dist[top]**2)
    err = abs(factor[:, None]*ref[idx] + shift[:, None] - pos[top])
    consistent = (err < 9) & (abs(factor[:, None] / factor - 1) < .55)
    plausible = (abs(shift) < 38) & (abs(factor) > .33) & (abs(factor) < 1.35)
    consistent &= plausible[:, None]
    best = (consistent @ affinity).argmax()
    keep = np.flatnonzero(consistent[best])
    if not len(keep):
        return np.zeros(4)
    # Ignore multiple orientations at the same keypoint.
    _, unique = np.unique(ref[idx[keep]], return_index=True)
    good = keep[unique]
    return np.array([affinity[good].sum(), len(good), affinity[good].max(),
                     np.std(ref[idx[good]])])


def geometry(queries, references, workers):
    cached = lru_cache(maxsize=4000)(describe)

    def one(i):
        views = [describe(p) for p in queries[i]]
        return np.array([[[consistency(q, cached(path)) for path in pair] for q in views]
                         for pair in references[i]], dtype=np.float32)

    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return np.stack(list(tqdm(pool.map(one, range(len(queries))), total=len(queries),
                                  desc="Matching keypoints", mininterval=10)))
