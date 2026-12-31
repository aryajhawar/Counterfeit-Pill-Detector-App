"""Measure local deformation, ink directions and stroke changes on aligned print regions."""

import cv2
import numpy as np

from package_analysis.models.foil import flatten_light


def ink(im):
    # Trim boundary pixels before measuring stroke directions. Preserve native aspect ratio.
    h, w = im.shape[:2]
    dy, dx = max(1, h // 16), max(1, w // 16)
    core = im[dy:-dy, dx:-dx]
    plane = cv2.cvtColor(core, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lo, mid, hi = np.percentile(plane, [5, 50, 95])
    a = np.float32(np.clip((plane - lo) / max(hi - lo, 1), 0, 1))
    x = cv2.Sobel(a, -1, 1, 0)
    y = cv2.Sobel(a, -1, 0, 1)
    mag, angle = cv2.cartToPolar(x, y)
    angle = np.mod(angle + np.pi / 2, np.pi) - np.pi / 2
    hist = np.histogram(angle, range=(-np.pi / 2, np.pi / 2), bins=30, weights=mag)[0]
    hist /= max(1.0, hist.sum())
    direction = np.sum(x * y) / max(1.0, np.sum(x * x))
    # Displacement of vertical edges between rows, in native pixels per row.
    shear = []
    for gap in sorted(set((1, 2, max(3, h // 8)))):
        if gap >= x.shape[0] - 1:
            continue
        start = x[:-gap]
        end = x[gap:]
        width = min(int(np.ceil(gap * 0.9)), (x.shape[1] - 1) // 3)
        if not width:
            continue
        vals = cv2.matchTemplate(end, start[:, width:-width], cv2.TM_CCORR_NORMED)[0]
        peak = np.argmax(vals)
        shift = np.arange(-width, width + 1) / gap
        shear.extend(
            [shift[peak], shift @ vals / max(0.01, np.abs(vals).sum()), vals[peak] - vals[width]]
        )
    shear = (shear + [0.0] * 9)[:9]
    measures = []
    for binary in (a < 0.35, a > 0.65):
        mask = np.uint8(binary)
        distance = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        distance = np.minimum(distance, h)
        radii = distance[(distance >= cv2.dilate(distance, np.ones((3, 3), np.uint8))) & binary]
        measures.extend(
            [
                mask.mean(),
                distance.mean() / h,
                *np.percentile(radii if len(radii) else [0], [20, 50, 80]) / h,
                (distance > 1.5).mean(),
                (distance > 2.5).mean(),
            ]
        )
    distribution = np.array(
        [a.mean(), a.std(), (a < 0.15).mean(), (a > 0.85).mean(), np.mean(mag), np.std(mag)]
    )
    chroma = cv2.cvtColor(core, cv2.COLOR_BGR2LAB)[:, :, 1:].astype(float)
    colors = np.percentile(chroma, [10, 50, 90], axis=(0, 1)).ravel()
    return np.r_[direction, shear, hist, measures, distribution, colors]


def motion(ref, im):
    def plane(patch):
        v = cv2.resize(flatten_light(patch), (152, 56), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(v, (3, 3), 0.65)

    a, b = plane(ref), plane(im)

    def diff(u, v):
        aa = u[4:-4, 8:-8]
        bb = v[4:-4, 8:-8]
        errors = np.abs(aa - bb).reshape(3, 16, 8, 17).mean(axis=(1, 3))
        return [
            errors.mean(),
            errors.std(),
            errors.max(),
            np.median(errors),
            np.mean(aa * bb),
            np.mean(aa * bb < 0),
        ]

    flow = cv2.calcOpticalFlowFarneback(127 + a * 36, 127 + b * 36, None, 0.5, 3, 13, 3, 5, 1.1, 0)
    # Only the low-frequency component may deform the reference. Retain the residual.
    low = cv2.GaussianBlur(flow, (0, 0), 6)
    residual = flow - low
    grid = np.indices(a.shape, dtype=np.float32)[::-1].transpose(1, 2, 0)
    corrected = cv2.remap(
        b, grid + np.clip(low, -5, 5), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
    )
    dy, dx = np.gradient(low, axis=(0, 1))
    area = (1 + dx[:, :, 0]) * (1 + dy[:, :, 1]) - dx[:, :, 1] * dy[:, :, 0]
    stats = []
    for v in (
        low[:, :, 0],
        low[:, :, 1],
        dy[:, :, 0],
        dx[:, :, 1],
        area,
        residual[:, :, 0],
        residual[:, :, 1],
    ):
        stats.extend([v.mean(), v.std(), np.mean(np.abs(v))])
    before, after = np.array(diff(a, b)), np.array(diff(a, corrected))
    return np.r_[before, after, before - after, stats]


def extra(ref, im):
    a = ink(ref)
    b = ink(im)
    return np.float32(np.r_[motion(ref, im), b, np.abs(a - b)])
