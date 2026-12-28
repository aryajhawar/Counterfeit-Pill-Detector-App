"""Multi-angle spatial matching of dense character probabilities for both faces."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from tqdm import tqdm

SIDE = 12
CHANNELS = 8
STATS = 8
ANGLES = (0, -10, 10)
ZOOMS = (12, 15, 18)
BORDER = 2


def smooth(m):
    channels = np.sqrt(m.transpose(1, 2, 0).astype(np.float32) / 255.)
    return cv2.GaussianBlur(channels, (3, 3), .65)


def normalize(x, floor):
    return x / np.sqrt(np.einsum("ij,ij->i", x, x)[:, None] + floor)


def windows(m):
    x = smooth(m)
    h, w = x.shape[:2]
    views = []
    for angle in ANGLES:
        rotated = x if not angle else cv2.warpAffine(
            x, cv2.getRotationMatrix2D(((w-1)/2, (h-1)/2), angle, 1.), (w, h))
        for size in ZOOMS:
            v = cv2.resize(rotated, (size, size))
            margin = (SIDE + BORDER*2 - size) // 2
            if margin >= 0:
                v = np.pad(v, ((margin, margin+size%2), (margin, margin+size%2), (0, 0)))
            else:
                v = v[-margin:-margin+SIDE+2*BORDER, -margin:-margin+SIDE+2*BORDER]
            blocks = sliding_window_view(v, (SIDE, SIDE), axis=(0, 1))
            views.append(blocks.transpose(0, 1, 3, 4, 2).reshape(-1, SIDE*SIDE*x.shape[2]))
    return normalize(np.concatenate(views), 1.)


def evidence(query, templates):
    """Compare all four quarter turns and refine small residual rotations."""
    views = np.stack([windows(m) for m in query])
    flat = views.reshape(-1, views.shape[-1])
    scores = flat @ templates.T
    peaks = scores.reshape(4, len(ANGLES), -1, len(templates)).max(2)
    turns = peaks.max(1)
    best = scores.argmax(0)
    q = flat[best].reshape(len(templates), SIDE, SIDE, -1)
    r = templates.reshape(q.shape)

    def dot(x, y):
        return np.einsum("ijkl,ijkl->ijk", x, y)

    qq, rr, qr = dot(q, q), dot(r, r), dot(q, r)
    # Suppress low-confidence alternatives and compare narrow character peaks.
    sharp = dot(q*q, r*r) / np.sqrt((dot(q*q, q*q)+1e-8)*(dot(r*r, r*r)+1e-8))
    angle_gain = turns.max(0) - peaks[:, 0].max(0)
    strength = np.sqrt(qq * rr)
    local = np.stack([qq, rr, qr, qq+rr-2*qr, strength-qr, sharp*strength,
                      q.max(-1)**2, r.max(-1)**2], axis=1) * SIDE**2
    stats = np.stack([turns.max(0), turns.mean(0), np.sort(turns, axis=0)[-2],
                      angle_gain, (sharp*strength).sum((1,2)), strength.sum((1,2)),
                      qq.sum((1,2)), rr.sum((1,2))], axis=1)
    return np.column_stack([stats, local.reshape(len(q), -1)]).astype(np.float16)


def align(query, refs, lookup, workers):
    refs = normalize(np.stack([cv2.resize(smooth(m), (SIDE, SIDE)).ravel() for m in refs]), .5)
    n, k = lookup.shape

    def one(index):
        which = (2*lookup[index//2, :, None] + np.arange(2)).ravel()
        return evidence(query[index], refs[which])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        result = list(tqdm(pool.map(one, range(2*n)), total=2*n, mininterval=15,
                           desc="V10 character alignment"))
    return np.stack(result).reshape(n, 2, k, 2, -1).transpose(0, 2, 1, 3, 4).copy()
