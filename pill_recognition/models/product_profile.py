"""Learned visual deviations from two reference faces of a particular product."""

import numpy as np
from scipy.special import expit

VERSION = "product_profile_v1"
SCALES = ((0, 128), (128, 384), (384, 896))


def profiles(pairs, bank):
    """Per-face normalizers from opposite-side and nearest other product similarities.

    Both arrays have shape (products, 2, 896). Matching gallery products are
    excluded by index when pairs is bank. External pairs have no catalog index.
    """
    internal = pairs is bank
    if len(bank) < 5 or pairs.shape[1:] != (2, 896) or bank.shape[1:] != (2, 896):
        raise ValueError("Expected multiscale two-face prototypes")
    faces = pairs.reshape(-1, 896)
    refs = bank.reshape(-1, 896)
    # Find four distinct nearby products in the frozen V5 space. Measure their
    # texture and intermediate similarity as well as their global similarity.
    nearby = []
    for start in range(0, len(faces), 128):
        q = faces[start : start + 128]
        sim = (q[:, 384:] @ refs[:, 384:].T).reshape(len(q), -1, 2)
        best = sim.max(2)
        if internal:
            best[np.arange(len(q)), (start + np.arange(len(q))) // 2] = -np.inf
        ids = np.argpartition(-best, 3, axis=1)[:, :4]
        sides = np.take_along_axis(sim.argmax(2), ids, axis=1)
        nearby.append(ids * 2 + sides)
    close = refs[np.vstack(nearby)]

    def cosine(a, b):
        return np.stack([(a[..., i:j] * b[..., i:j]).sum(-1) for i, j in SCALES], axis=-1)

    own = cosine(faces, faces.reshape(-1, 2, 896)[:, ::-1].reshape(-1, 896))
    density = cosine(faces[:, None], close).mean(1)
    return np.column_stack([own, density])


def features(x, profile):
    # The last four comparison channels are texture, middle, global and V12 print.
    if x.shape[-1] != 36 or profile.shape[-1] != 6:
        raise ValueError("Wrong comparison width")
    x = np.asarray(x, dtype=float)
    dist = 1 - x[..., 32:35]
    opposite, density = np.split(profile, 2, axis=-1)
    relative = dist / np.maximum(1 - density, 0.035)
    asymmetry = dist * (1 - opposite)
    details = x[..., [0, 4, 9, 16, 35]]
    interactions = details * (1 - density[..., 2:3])
    result = np.concatenate(
        [x, np.broadcast_to(profile, (*x.shape[:-1], 6)), relative, asymmetry, interactions],
        axis=-1,
    )
    if not np.isfinite(result).all():
        raise ValueError("Non-finite comparison")
    return result


def support(x, model):
    z = np.clip((x - model["mean"]) / model["std"], -6, 6)
    return z @ model["coef"] + model["intercept"]


def deviation(target, other, conflict):
    """Require distinct sides for two views. Never manufacture a missing view."""
    if target.shape[-2:] not in ((1, 2), (2, 2)) or other.shape != target.shape[:-1]:
        raise ValueError("Expected one or two photographs and two reference faces")
    if not 0 <= conflict <= 1 or not np.isfinite(target).all() or not np.isfinite(other).all():
        raise ValueError("Invalid product evidence")
    if target.shape[-2] == 1:
        assigned = target.max(-1)
    else:
        straight = np.diagonal(target, axis1=-2, axis2=-1)
        reverse = np.diagonal(target[..., ::-1], axis1=-2, axis2=-1)
        delta = (straight - reverse).sum(-1, keepdims=True)
        assigned = np.where(
            delta > 0, straight, np.where(delta < 0, reverse, (straight + reverse) / 2)
        )
    # Low support alone is unreliable on blurry or blank sides. The conflict
    # term requires a rival whose own match is plausible.
    weak = expit(-assigned / 2)
    rival = expit(other) * np.maximum(0, 2 * expit((other - assigned) / 2) - 1)
    anomaly = (1 - conflict) * weak + conflict * rival
    return 0.75 * anomaly.max(-1) + 0.25 * anomaly.mean(-1)


def score(x, others, model):
    return deviation(support(x, model), support(others, model).max(-1), model["conflict"])


def automatic(raw, previous):
    # Only the post-identification workflow has pair and imprint screen scores.
    return 0.5 * raw + 0.5 * previous
