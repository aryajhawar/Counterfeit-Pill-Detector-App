"""Multiscale stroke comparisons and an extra OCR pass on localized ink."""

from collections import defaultdict

import cv2
import numpy as np

from package_analysis.models.foil import recognizer
from package_analysis.models.foil_digits import WINDOWS, consensus
from package_analysis.models.print_regions import gray


def contrast(im):
    # Seek the channel with the clearest print, including colored ink on silver.
    planes = [gray(im), *cv2.split(im)]

    def spread(a):
        return np.ptp(np.percentile(a, [7, 93]))

    g = max(planes, key=spread)
    low, high = np.percentile(g, [3, 97])
    g = np.float32(np.clip((g.astype(float) - low) / max(1, high - low), 0, 1))
    if np.median(g) < 0.45:
        g = 1 - g
    return g


def ink_views(im, product, length):
    h, w = im.shape[:2]
    x, y, u, v = np.rint(np.array(WINDOWS.get(product, (0, 0, 1, 1))) * [w, h, w, h]).astype(int)
    part = im[y:v, x:u]
    if min(part.shape[:2]) < 5:
        part = im
    g = contrast(part)
    p = cv2.resize(g, (max(36, 48 * length), 72), interpolation=cv2.INTER_CUBIC)
    smooth = cv2.GaussianBlur(p, (0, 0), 1.0)
    # Use smoothed foreground projections to remove blank margins above and below the text.
    darkness = np.clip(0.76 - smooth, 0, 1)
    ink = darkness.mean(1)
    indices = np.flatnonzero(ink > 0.23 * ink.max())
    if len(indices) >= 18:
        p = p[max(0, indices[0] - 2) : indices[-1] + 3]
    clean = cv2.GaussianBlur(p, (0, 0), 0.85)
    sharp = cv2.addWeighted(clean, 1.7, cv2.GaussianBlur(clean, (0, 0), 3.0), -0.7, 0)
    for data in (clean, sharp):
        a = np.uint8(np.clip((data - 0.08) * 320, 0, 255))
        for height, width in [(36, 23), (36, 31), (48, 32), (48, 42)]:
            tile = cv2.resize(a, (min(212, width * length), height), interpolation=cv2.INTER_AREA)
            pad = (64 - height) // 2
            yield cv2.copyMakeBorder(tile, pad, pad, 16, 16, cv2.BORDER_CONSTANT, value=255)


def read_ink(samples, device):
    from easyocr.recognition import get_text

    engine = recognizer(device)
    ignore = "".join(c for c in engine.character if c not in "0123456789.,")
    votes = defaultdict(list)
    for start in range(0, len(samples), 48):
        tiles = [
            (j, tile)
            for j, s in enumerate(samples[start : start + 48], start)
            for tile in ink_views(*s)
        ]
        for i, text, conf in get_text(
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
            votes[i].append((text, conf))
    return [consensus(votes[i]) for i in range(len(samples))]


def strokes(g):
    """Estimate directional structure and stroke occupancy at native resolution."""
    h, w = g.shape
    out = []
    for sigma in (0.65, 1.5):
        smooth = cv2.GaussianBlur(g, (0, 0), sigma)
        gx = cv2.Sobel(smooth, -1, 1, 0)
        gy = cv2.Sobel(smooth, -1, 0, 1)
        mag = cv2.magnitude(gx, gy)
        level = np.percentile(mag, 75)
        weight = mag * (mag >= level)
        x = gx / (mag + 0.001)
        y = gy / (mag + 0.001)

        def mean(v):
            return (v * weight).sum() / max(0.01, weight.sum())

        # Summaries are independent of polarity and the direction of tilt.
        out.extend(
            [
                mean(x * x),
                mean(y * y),
                mean(x * y),
                abs(mean(x * y)),
                mean(np.abs(x * y)),
                mean(np.abs(x) > 0.95),
                mean(np.abs(y) > 0.95),
                mean(np.abs(x) > 0.99),
                mean(x**4),
                mean(y**4),
            ]
        )
        for d in (1, 2, 4):
            d = min(d, max(1, (h - 1) // 2))
            a, b = gx[:-d], gx[d:]
            # Estimate local horizontal drift for upright edges via row correlations.
            r = min(d + 1, max(1, (w - 1) // 3))
            response = cv2.matchTemplate(b, a[:, r:-r], cv2.TM_CCORR_NORMED)[0]
            s = response[r]
            out.extend(
                [
                    s,
                    response.max() - s,
                    abs(response[r + 1] - response[r - 1]),
                    response.mean(),
                    response.std(),
                ]
            )
        lap = cv2.Laplacian(smooth, -1)
        out.extend(
            [
                np.abs(lap).mean(),
                np.mean(lap > 0),
                mag.mean(),
                mag.std(),
                np.mean(np.abs(lap) < 0.01),
                np.mean(mag < 0.05),
            ]
        )
    for scale in (0.32, 0.50, 0.68):
        mask = np.uint8(g < scale)
        d = np.minimum(cv2.distanceTransform(mask, cv2.DIST_L2, 3), h)
        eroded = cv2.erode(mask, np.ones((3, 3), np.uint8))
        out.extend(
            [
                mask.mean(),
                eroded.mean(),
                (mask - eroded).mean(),
                eroded.sum() / max(1.0, mask.sum()),
                d.mean() / h,
                d.std() / h,
            ]
        )
    for axis in (0, 1):
        p = g.mean(axis)
        out.extend([p.std(), np.abs(np.diff(p)).mean(), np.ptp(p)])
    return np.asarray(out, dtype=np.float32)


def local_similarity(a, b):
    """Bounded local shifts and relative gain from correcting an apparent shear."""
    h, w = a.shape
    size = (min(248, max(60, w)), min(64, max(16, h)))
    ref, query = (cv2.resize(v, size, interpolation=cv2.INTER_AREA) for v in (a, b))
    h2, w2 = ref.shape
    y, x = np.indices(ref.shape, dtype=np.float32)
    responses = []
    for slope in (-0.50, -0.25, 0.0, 0.25, 0.50):
        adjusted = cv2.remap(
            query,
            x + slope * (y - h2 / 2) * (h / w) * (w2 / h2),
            y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        padded = cv2.copyMakeBorder(adjusted, 3, 3, 4, 4, cv2.BORDER_REFLECT)
        scores = []
        for left, right in zip(
            np.linspace(0, w2, 5, dtype=int)[:-1], np.linspace(0, w2, 5, dtype=int)[1:]
        ):
            tile = ref[:, left:right]
            corr = cv2.matchTemplate(padded[:, left : right + 8], tile, cv2.TM_CCOEFF_NORMED)
            scores.append(float(corr.max()) if tile.std() > 0.025 else 0.0)
        responses.append(scores)
    m = np.array(responses)
    lift = m.max(0) - m[2]
    return [
        m[2].mean(),
        m[2].min(),
        m[2].std(),
        m.mean(1).max() - m[2].mean(),
        m.mean(1).std(),
        lift.mean(),
        lift.max(),
        np.median(lift),
        m.max(0).mean(),
    ]


def details(ref, im, kind):
    # Exclude a rim so interpolation at crop boundaries is not a feature.
    def core(p):
        h, w = p.shape[:2]
        y = min(max(1, h // 15), (h - 5) // 2)
        x = min(max(1, w // 12), (w - 5) // 2)
        return contrast(p[max(y, 0) : h - max(y, 0), max(x, 0) : w - max(x, 0)])

    a, b = core(ref), core(im)
    sim = local_similarity(a, b)
    v = strokes(b)
    delta = v - strokes(a)
    # Compare the center with adjacent print, useful on missing logos and partial lines.
    locality = []
    for patch in (a, b):
        for n in (3, 5):
            blocks = np.array_split(patch, n, axis=1)
            c = np.array([z.std() for z in blocks])
            locality.extend([c.mean(), c.min(), c[n // 2], c[n // 2] / max(c.mean(), 0.01)])
    return np.float32(np.r_[sim, locality, v, delta, np.abs(delta)])
