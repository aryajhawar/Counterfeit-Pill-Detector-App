"""Discard the camera border upstream of localization and every feature branch."""

import cv2
import numpy as np

RIM = 12


def interior(image):
    if image is None or min(image.shape[:2]) < 64:
        raise ValueError("Expected a readable photograph at least 64 pixels across")
    return image[RIM:-RIM, RIM:-RIM].copy()


def foreground(tokens, shape):
    """Estimate the central object by comparing patch tokens to center and rim samples."""
    h, w = tokens.shape[:2]
    y, x = np.mgrid[:h, :w]
    radius = np.maximum(np.abs((x + 0.5) / w - 0.5), np.abs((y + 0.5) / h - 0.5))
    fg = tokens[radius < 0.14]
    bg = tokens[radius > 0.42]

    def affinity(features):
        s = tokens.reshape(-1, tokens.shape[-1]) @ features.T
        return np.partition(s, -5, axis=1)[:, -5:].mean(1).reshape(h, w)

    contrast = affinity(fg) - affinity(bg)
    field = contrast + 0.32 * (0.33 - radius)
    field = cv2.GaussianBlur(field.astype("float32"), (3, 3), 0.65)
    mask = (field > -0.035).astype("uint8")
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, labels = cv2.connectedComponents(mask)
    mid = labels[h // 2, w // 2]
    if not mid or (labels == mid).mean() < 0.055:
        mask = (radius < 0.38).astype("uint8")
    else:
        mask = (labels == mid).astype("uint8")
    smooth = cv2.resize(mask.astype("float32"), shape[:2][::-1], interpolation=cv2.INTER_LINEAR)
    return (smooth > 0.22).astype("uint8") * 255


def aligned(im, mask):
    """Preserve object proportions and real camera detail for local matching."""
    clean = np.full_like(im, 127)
    clean[mask > 0] = im[mask > 0]
    (x, y), (w, h), angle = cv2.minAreaRect(cv2.findNonZero(mask))
    if w < h:
        angle += 90
        w, h = h, w
    transform = cv2.getRotationMatrix2D((x, y), angle, 300 / max(w, h, 1))
    transform[:, 2] += np.array([160 - x, 160 - y])
    return cv2.warpAffine(clean, transform, (320, 320), borderValue=(127,) * 3)


def keypoints(image, mask):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    points, desc = cv2.SIFT_create(contrastThreshold=0.022).detectAndCompute(gray, mask)
    if desc is None:
        return np.empty((0, 4), np.float32), np.empty((0, 128), np.uint8)
    keep = sorted(range(len(points)), key=lambda i: -points[i].response)[:950]
    geometry = np.float32([[*points[i].pt, points[i].size, points[i].angle] for i in keep])
    return geometry, desc[keep].astype(np.uint8)
