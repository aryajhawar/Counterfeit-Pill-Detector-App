"""Cross-view retrieval over masked image features and local keypoint geometry."""

import cv2
import numpy as np
import torch

from package_analysis.reference_matching import product_max, similarity


# Ordered by retrieval rank only. No query labels or filenames enter candidate mining.
def components(q, r):
    return [q[:, a:b] @ r[:, a:b].T for a, b in ((0, 512), (512, 896), (896, 1280))]


def shortlist(sim, labels, products):
    """Search multiple views per product without letting large classes crowd out peers."""
    first = []
    for k in products:
        idx = np.flatnonzero(labels == k)
        order = np.argsort(-sim[:, idx], axis=1, kind="stable")
        first.append(idx[order[:, : min(3, len(idx))]])
    best = np.stack([i[:, 0] for i in first], axis=1)
    pos = np.arange(len(sim))[:, None]
    classes = np.argsort(-sim[pos, best], axis=1, kind="stable")
    selected = []
    for i, order in enumerate(classes):
        ids = [first[j][i, 0] for j in order[:16]]
        ids.extend(v for j in order[:8] for v in first[j][i, 1:])
        selected.append(np.asarray(ids))
    return selected


def root(desc):
    x = desc.astype(np.float32)
    return np.sqrt(x / np.maximum(x.sum(1, keepdims=True), 1))


def consensus(query, ref, neighbors):
    """Reward distinctive matches that agree on the mapping between package surfaces."""
    best, second, idx = neighbors.T
    ratio = np.sqrt(np.maximum(0, 1 - best) / np.maximum(1e-6, 1 - second))
    good = np.flatnonzero((ratio < 0.89) & (best > 0.66) & (second < 0.9999))
    good = good[np.argsort(ratio[good])]
    _, keep = np.unique(idx[good], return_index=True)
    good = good[keep]
    if len(good) < 4:
        return 0.0
    left = query[good]
    right = ref[idx[good].astype(int)]
    # Use a similarity fit first, then allow a modest perspective change.
    transform, mask = cv2.estimateAffinePartial2D(
        left[:, :2].copy(),
        right[:, :2].copy(),
        ransacReprojThreshold=12,
        maxIters=400,
        confidence=0.99,
    )
    if transform is None:
        return 0.0
    scale = np.linalg.norm(transform[0, :2])
    if not 0.13 < scale < 8:
        return 0.0
    consistent = mask.ravel().astype(bool)
    if consistent.sum() >= 5:
        fit, _ = cv2.findHomography(left[consistent, :2], right[consistent, :2], 0)
        if fit is not None and np.isfinite(fit).all():
            moved = cv2.perspectiveTransform(left[:, None, :2].copy(), fit)[:, 0]
            consistent |= np.linalg.norm(moved - right[:, :2], axis=1) < 6
    # Reject implausible local scales and duplicate keypoint orientations.
    consistent &= np.abs(np.log(right[:, 2] / (scale * left[:, 2]))) < 0.85
    valid = np.flatnonzero(consistent)
    _, unique = np.unique(np.round(left[valid, :2]), axis=0, return_index=True)
    hit = good[valid[unique]]
    if len(hit) < 4:
        return 0.0
    cells = len(np.unique(query[hit, :2] // 65, axis=0))
    quality = np.clip((0.92 - ratio[hit]) / 0.28, 0.2, 1.2)
    return float(max(0, quality.sum() + 0.5 * min(len(hit), cells) - 2.2))


class LocalIndex:
    """Keep descriptors in compact host memory. Compare only the neural shortlist."""

    def __init__(self, refs, device):
        self.refs = refs
        self.device = device
        self.dtype = torch.float16 if device == "mps" else torch.float32

    @torch.inference_mode()
    def match(self, query, indices):
        xy, desc = query
        scores = np.zeros(len(self.refs), np.float32)
        if len(xy) < 4:
            return scores
        idx = [i for i in indices if len(self.refs[i][0]) >= 4]
        if not idx:
            return scores
        q = torch.from_numpy(root(desc)).to(self.device, dtype=self.dtype)
        for start in range(0, len(idx), 16):
            chosen = idx[start : start + 16]
            bank = np.zeros((len(chosen), 950, 128), np.float32)
            for j, i in enumerate(chosen):
                data = self.refs[i][1]
                bank[j, : len(data)] = root(data)
            ref = torch.from_numpy(bank).to(self.device, dtype=self.dtype)
            sim = q @ ref.transpose(1, 2)
            values, positions = sim.topk(2, dim=-1)
            evidence = (
                torch.cat([values.float(), positions[:, :, :1].float()], dim=-1).cpu().numpy()
            )
            for i, nn in zip(chosen, evidence):
                scores[i] = consensus(xy, self.refs[i][0], nn)
        return scores


def match_local(q, r, labels, products, queries, index):
    res, cls, patch = components(q, r)
    ids = shortlist(0.2 * res + 0.50 * cls + 0.30 * patch, labels, products)
    return np.stack([index.match(query, order) for query, order in zip(queries, ids)])


def aggregate(mat, labels, products, alpha):
    peaks = product_max(mat, labels, products)
    if not alpha:
        return peaks
    runner = []
    for k in products:
        values = mat[:, labels == k]
        runner.append(np.sort(values, axis=1)[:, -min(2, values.shape[1]) :].mean(1))
    return (1 - alpha) * peaks + alpha * np.column_stack(runner)


def predict(q, r, labels, products, local, model):
    res = similarity(q[:, :512], r[:, :512], model)
    _, cls, patch = components(q, r)
    semantic = cls * 0.65 + patch * 0.35
    neural = res * model["cnn"] + semantic * (1 - model["cnn"])
    visual = aggregate(neural, labels, products, model["pool"])
    geo = aggregate(1 - np.exp(-local / model["scale"]), labels, products, 0.18)
    return visual * (1 - model["art"]) + geo * model["art"], visual, geo
