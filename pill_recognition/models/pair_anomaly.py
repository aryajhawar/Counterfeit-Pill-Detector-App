"""Symmetric, image-only evidence for a visual inconsistency screen after V12."""
import cv2
import numpy as np
from scipy.special import expit

VERSION = "v12_pair_anomaly_v1"


def interior(path):
    """Sample the interior of a centered crop. Compare capsule halves in either order."""
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Unreadable image {path}")
    rows, cols = [np.flatnonzero(image.mean(axis=a) > 3) for a in ((1, 2), (0, 2))]
    if not len(rows) or not len(cols):
        raise ValueError("Blank image")
    crop = image[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1]
    if len(rows) > len(cols):
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
    h, w = crop.shape[:2]
    tile = cv2.resize(crop, (96, 64), interpolation=cv2.INTER_AREA).astype(float)
    halves = np.stack([tile[21:43, i:i+18] for i in (20, 58)])
    # Log chromaticity reduces the effect of global exposure changes.
    quantiles = np.percentile(halves, [25, 50, 75], axis=(1, 2))
    log = np.log(quantiles[1] + 10)
    chroma = log - log.mean(1, keepdims=True)
    return np.r_[h/w, chroma.ravel(), log.mean(), (quantiles[2]-quantiles[0]).mean()/255]


def pair_features(pixels, embeddings, gallery):
    """Distances between the two photos and support from a common gallery ID."""
    a, b = pixels[:, 0], pixels[:, 1]
    left, right = [v[:, 1:7].reshape(-1, 2, 3) for v in (a, b)]
    distances = [np.linalg.norm(left-r, axis=-1) for r in (right, right[:, ::-1])]
    chroma = np.linalg.norm(left.mean(1)-right.mean(1), axis=1)
    blocks = [np.column_stack([abs(a[:, 0]-b[:, 0]), chroma,
                               np.minimum(*(d.mean(1) for d in distances)),
                               np.minimum(*(d.max(1) for d in distances)),
                               abs(a[:, 7]-b[:, 7]), abs(a[:, 8]-b[:, 8])])]
    for start, end in ((0, 128), (128, 384), (384, 896)):
        q, g = embeddings[..., start:end], gallery[..., start:end]
        pair_cosine = (q[:, 0]*q[:, 1]).sum(1)
        # Compare independent best face matches to the best joint assignment.
        batches = []
        for i in range(0, len(q), 48):
            sim = q[i:i+48] @ g.reshape(-1, end-start).T
            best = sim.max(-1)
            sim = sim.reshape(len(sim), 2, len(g), 2)
            scores = np.maximum(sim[:, 0, :, 0] + sim[:, 1, :, 1],
                                sim[:, 0, :, 1] + sim[:, 1, :, 0]) * .5
            top = scores.max(1)
            batches.append(np.column_stack([1-top, best.mean(1)-top,
                                            1-best.min(1), top-scores.mean(1)]))
        blocks.append(np.column_stack([1-pair_cosine, np.vstack(batches)]))
    result = np.column_stack(blocks)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite cross-view features")
    return result


def research_label(flagged, ambiguous):
    if flagged:
        return "counterfeit_suspected"
    return "inconclusive" if ambiguous else "real_looking"


def components(state, x, discrepancy, gap):
    """Return independent diagnostics. Scores are not calibrated probabilities."""
    if not all(np.isfinite(v).all() for v in (x, gap, discrepancy)) or np.any(gap < 0):
        raise ValueError("Invalid anomaly evidence")
    z = (np.log1p(100*np.maximum(x, 0)) - state["center"]) / state["scale"]
    z = np.clip(z, -8, 8)
    scores = {"reference": np.asarray(discrepancy), "ambiguity": -np.log(.01+gap)}
    if "precision" in state:
        scores["distance"] = np.sqrt(np.maximum(0, np.sum((z @ state["precision"]) * z, axis=1)))
    for name, params in state["linear"].items():
        scores[name] = z @ params["coef"] + params["bias"]
    for name, forest in state["boost"].items():
        score = np.full(len(x), float(forest["bias"]))
        for tree in forest["trees"]:
            feature, threshold, left, right, value = map(np.asarray, tree)
            nodes = np.zeros(len(z), dtype=int)
            for _ in range(4):  # At most three splits and one leaf.
                active = np.flatnonzero(left[nodes] >= 0)
                if not active.size:
                    break
                idx = nodes[active]
                take_left = z[active, feature[idx]].astype(np.float32) <= threshold[idx]
                nodes[active] = np.where(take_left, left[idx], right[idx])
            else:
                raise ValueError("Invalid tree depth")
            score += value[nodes]
        scores[name] = score
    return scores


def normalize(scores, scalers):
    return {name: (score-scalers[name][0])/scalers[name][1] for name, score in scores.items()}


def combine(scores, weights):
    """Combine bounded scores so a single extreme feature cannot dominate."""
    values = [w * expit(scores[k]) for k, w in weights.items()]
    score = sum(values) / sum(weights.values())
    if not np.isfinite(score).all():
        raise ValueError("Nonfinite anomaly score")
    return score
