"""Reference-aligned inspection of explicit printed fields."""

import re
from decimal import Decimal, InvalidOperation
from functools import lru_cache

import cv2
import numpy as np

from package_analysis.training.print_audit.registration import bounds, master


def gray(im):
    return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)


def region(im, spec, kind):
    x, y, u, v = bounds(spec, kind, im.shape)
    return im[y:v, x:u]


def extract(result, source, product, spec, kind):
    """Small translation refinement within the fixed homography. Missing pixels stay unknown."""
    warp, support, H = result
    ref = master(source, product)
    x, y, u, v = bounds(spec, kind, ref.shape)
    polygon = cv2.perspectiveTransform(np.float32([[[x, y], [u, y], [u, v], [x, v]]]), H)[0]
    sides = np.linalg.norm(polygon - np.roll(polygon, 1, axis=0), axis=1)
    if sides.min() < 6 or (support[y:v, x:u] > 250).mean() < 0.96:
        return None
    patch = ref[y:v, x:u]
    pad = min(8, max(2, (v - y) // 6))
    a, b = max(0, x - pad), max(0, y - pad)
    search = warp[b : v + pad, a : u + pad]
    response = cv2.matchTemplate(gray(search), gray(patch), cv2.TM_CCOEFF_NORMED)
    _, _, _, (dx, dy) = cv2.minMaxLoc(response)
    candidate = search[dy : dy + v - y, dx : dx + u - x]
    if candidate.size == 0 or gray(candidate).std() < 2:
        return None
    return patch, candidate, polygon


def digit_image(im):
    g = gray(im)
    low, high = np.percentile(g, [5, 95])
    g = np.uint8(np.clip((g.astype(float) - low) * 255 / max(high - low, 1), 0, 255))
    if np.median(np.r_[g[0], g[-1], g[:, 0], g[:, -1]]) < 125:
        g = 255 - g
    w = int(np.clip(52 * g.shape[1] / g.shape[0], 28, 168))
    return cv2.copyMakeBorder(cv2.resize(g, (w, 52)), 6, 6, 9, 9, cv2.BORDER_CONSTANT, value=255)


@lru_cache(None)
def reader():
    import easyocr

    return easyocr.Reader(["en"], gpu=False, detector=False, verbose=False)


def numeric(im):
    values = reader().recognize(
        digit_image(im), allowlist="0123456789.,", contrast_ths=0.0, reformat=False
    )
    if not values:
        return "", 0.0
    _, text, confidence = values[0]
    return text.replace(",", "."), float(confidence)


def discrepancy(value, expected):
    if not value or not expected or not re.fullmatch(r"\d+(?:\.\d+)?", value):
        return None
    try:
        return Decimal(value) != Decimal(expected)
    except InvalidOperation:
        return None


def visual_pair(ref, im):
    # Normalize size and light independently before comparing printed strokes.
    def planes(image):
        g = cv2.resize(gray(image), (144, 56), interpolation=cv2.INTER_AREA).astype(np.float32)
        z = (g - g.mean()) / (g.std() + 2)
        edges = cv2.magnitude(cv2.Sobel(z, -1, 1, 0), cv2.Sobel(z, -1, 0, 1))
        return z, edges

    a, e = planes(ref)
    b, f = planes(im)

    def corr(x, y):
        return np.sum(x * y) / max(1, np.linalg.norm(x) * np.linalg.norm(y))

    def compare(x, y):
        delta = np.abs(x - y)
        return [
            corr(x, y),
            corr(x.sum(0), y.sum(0)),
            corr(x.sum(1), y.sum(1)),
            delta.mean(),
            np.percentile(delta, 90),
            np.mean(x * y < 0),
        ]

    def edges_dist(x, y):
        d = cv2.distanceTransform((y < np.percentile(y, 80)).astype("uint8"), cv2.DIST_L2, 3)
        return d[x >= np.percentile(x, 80)].mean()

    err = np.abs(a - b).reshape(4, 14, 8, 18).mean((1, 3))
    return (
        compare(a, b)
        + compare(e, f)
        + [
            edges_dist(e, f),
            edges_dist(f, e),
            corr(cv2.GaussianBlur(a, (9, 9), 2), cv2.GaussianBlur(b, (9, 9), 2)),
            abs((a > 0).mean() - (b > 0).mean()),
            err.max(),
            err.std(),
        ]
    )


def feature_row(ref, im, kind, expected, ocr):
    text, confidence = ocr
    different = discrepancy(text, expected)
    return (
        visual_pair(ref, im)
        + [float(kind == name) for name in ("dosage", "typography", "logo", "information")]
        + [confidence if different is True else 0.0, confidence if different is False else 0.0]
    )
