"""Class-blind, quadrilateral package proposals with an explicit fallback."""

import cv2
import numpy as np


def proposals(image):
    scale = 360 / max(image.shape[:2])
    im = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = im.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(im, (5, 5), 0), cv2.COLOR_BGR2LAB)
    edges = cv2.Canny(im, 45, 125)
    rim = np.concatenate(
        [
            lab[:5].reshape(-1, 3),
            lab[-5:].reshape(-1, 3),
            lab[:, :5].reshape(-1, 3),
            lab[:, -5:].reshape(-1, 3),
        ]
    )
    distance = np.linalg.norm(lab - np.median(rim, 0), axis=-1)
    masks = [edges, (distance > 32).astype("uint8") * 255, (distance > 62).astype("uint8") * 255]
    result = []
    for kind, m in enumerate(masks):
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        for c in sorted(
            cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0],
            key=cv2.contourArea,
            reverse=True,
        )[:12]:
            hull = cv2.convexHull(c)
            area = cv2.contourArea(hull) / (h * w)
            if not 0.045 < area < 0.975:
                continue
            box = cv2.boxPoints(cv2.minAreaRect(hull))
            quad = cv2.approxPolyDP(hull, 0.035 * cv2.arcLength(hull, True), True)
            points = quad.reshape(4, 2).astype("float32") if len(quad) == 4 else box
            if np.min(np.linalg.norm(points - np.roll(points, 1, axis=0), axis=-1)) < 18:
                continue
            center = 1 - np.linalg.norm(points.mean(0) / [w, h] - 0.5)
            ratio = area * h * w / max(cv2.contourArea(box), 1)
            result.append((points / scale, np.array([area, center, ratio, kind == 0], float)))
    return result


def choose(items, weights):
    if items:
        return max(items, key=lambda p: p[1] @ weights)[0]


def cutout(image, weights):
    h, w = image.shape[:2]
    quad = choose(proposals(image), weights)
    ok = quad is not None
    if not ok:
        quad = np.float32([[0.06, 0.06], [0.94, 0.06], [0.94, 0.94], [0.06, 0.94]]) * [w, h]
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, quad.astype("int32"), 255)
    points = quad.astype("float32")
    if cv2.contourArea(points, oriented=True) < 0:
        points = points[::-1]
    lengths = np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1)
    points = np.roll(points, -int(lengths.argmax()), axis=0)
    if points[0, 1] > points[2, 1]:
        points = np.roll(points, 2, axis=0)
    width = 800
    height = int(np.clip(width * lengths.min() / lengths.max(), 160, 800))
    transform = cv2.getPerspectiveTransform(
        points, np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    )
    crop = cv2.warpPerspective(image, transform, (width, height), borderValue=(127,) * 3)
    return crop, mask, ok


def canvas(crop, color=(127, 127, 127)):
    out = np.full((224, 224, 3), color, np.uint8)
    h = max(1, round(216 * crop.shape[0] / crop.shape[1]))
    out[(224 - h) // 2 : (224 - h) // 2 + h, 4:220] = cv2.resize(
        crop, (216, h), interpolation=cv2.INTER_AREA
    )
    return out
