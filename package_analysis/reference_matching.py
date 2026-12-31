"""Compare a query with the enrolled photographs of every package."""

import numpy as np


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def product_max(scores, labels, products):
    return np.stack([scores[:, labels == k].max(1) for k in products], axis=1)


def similarity(q, r, model):
    def project(x):
        return normalize((x - model["mean"]) @ model["projection"].T)

    base = q @ r.T
    trained = project(q) @ project(r).T
    return (1 - model["blend"]) * base + model["blend"] * trained


def fuse(visual, artwork, text, model):
    return (1 - model["art"] - model["ocr"]) * visual + model["art"] * artwork + model["ocr"] * text


def assess(score, threshold, localized=True):
    if not localized or not np.isfinite(score) or abs(score - threshold) < 0.025:
        return "Inconclusive"
    return "Consistent" if score >= threshold else "Suspicious"
