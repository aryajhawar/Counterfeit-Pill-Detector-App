"""Recover difficult numbers using local contrast and independent OCR consensus."""

from collections import defaultdict

import cv2
import numpy as np

from package_analysis.models.foil import recognizer
from package_analysis.models.print_regions import discrepancy, gray

# Stable number subwindows from the enrolled crops, excluding surrounding words and symbols.
# Values are fractions of the original reference field. The full field remains in the vote.
WINDOWS = {
    "Udapa-Trio": (0.16, 0.04, 0.98, 0.99),
    "Gestorab": (0.10, 0.06, 0.82, 0.89),
    "Allegra": (0.17, 0.03, 0.99, 0.95),
    "Dolo-650": (0.09, 0.02, 0.92, 0.52),
    "Melecobalamine": (0.13, 0.46, 0.95, 0.98),
    "Vitamin E": (0.06, 0.24, 0.93, 0.80),
    "P-650": (0.15, 0.22, 0.93, 0.80),
    "Redotil": (0.02, 0.01, 0.97, 0.90),
    "Meftal 250 DT": (0.01, 0.15, 0.99, 0.89),
}


def panels(im, key, length):
    g = gray(im)
    h, w = g.shape
    x, y, u, v = np.rint(
        np.array(WINDOWS.get(key, (0.04, 0.05, 0.96, 0.95))) * [w, h, w, h]
    ).astype(int)
    sub = g[y:v, x:u]
    if min(sub.shape) < 4:
        sub = g
    for part in (g, sub):
        low, high = np.percentile(part, [4, 91])
        a = np.uint8(np.clip((part.astype(float) - low) * 255 / max(1, high - low), 0, 255))
        if np.median(a) < 97:
            a = 255 - a
        a = cv2.GaussianBlur(a, (3, 3), 0.6)
        _, binary = cv2.threshold(a, 0, 255, cv2.THRESH_OTSU)
        sharp = cv2.addWeighted(a, 1.8, cv2.GaussianBlur(a, (7, 7), 1.4), -0.8, 0)
        for form, scale in [(a, 27), (a, 40), (binary, 29), (sharp, 34), (sharp, 23)]:
            tile = cv2.resize(form, (min(210, scale * length), 42), interpolation=cv2.INTER_CUBIC)
            yield cv2.copyMakeBorder(tile, 11, 11, 15, 15, cv2.BORDER_CONSTANT, value=255)


def consensus(votes):
    by_value = defaultdict(list)
    for text, confidence in votes:
        value = text.replace(",", ".")
        if discrepancy(value, "0") is not None:
            by_value[value].append(float(confidence))
    if not by_value:
        return "", 0.0, 0.0, 0
    ranking = sorted(((sum(c), v) for v, c in by_value.items()), reverse=True)
    top, value = ranking[0]
    runner = ranking[1][0] if len(ranking) > 1 else 0.0
    return value, top / len(votes), (top - runner) / len(votes), len(by_value[value])


def recover(samples, device):
    """Read without supplying the reference string to the decoder."""
    from easyocr.recognition import get_text

    engine = recognizer(device)
    ignore = "".join(c for c in engine.character if c not in "0123456789.,")
    votes = defaultdict(list)
    for i in range(0, len(samples), 48):
        tiles = [
            (j, v)
            for j, (im, key, length) in enumerate(samples[i : i + 48], i)
            for v in panels(im, key, length)
        ]
        for j, text, c in get_text(
            engine.character,
            64,
            256,
            engine.recognizer,
            engine.converter,
            tiles,
            ignore_char=ignore,
            batch_size=64,
            contrast_ths=0.0,
            workers=0,
            device=device,
        ):
            votes[j].append((text, c))
    return [consensus(votes[j]) for j in range(len(samples))]
