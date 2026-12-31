"""Controlled, in-memory challenges to isolated regions, never full package images."""

import hashlib

import cv2
import numpy as np

from package_analysis.models.print_regions import gray, region
from package_analysis.training.print_audit.registration import master


def changed_number(text, seed):
    candidates = [i for i, s in enumerate(text) if s.isdigit() and (i != 0 or "." not in text)]
    i = candidates[seed % len(candidates)]
    options = [d for d in "123456789" if d != text[i]]
    return text[:i] + options[(seed // 7) % len(options)] + text[i + 1 :]


def render_number(text, patch, font, thick):
    h, w = patch.shape[:2]
    (tw, th), _ = cv2.getTextSize(text, font, 2, thick)
    mask = np.zeros((th + 12, tw + 12), np.uint8)
    cv2.putText(mask, text, (6, th + 5), font, 2, 255, thick, cv2.LINE_AA)
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA).astype(float) / 255.0
    luminance = gray(patch)
    edge = np.r_[luminance[:, 0], luminance[:, -1], luminance[0], luminance[-1]]
    light = np.median(edge) > np.mean(luminance)
    fg, bg = np.percentile(patch, [6, 94] if light else [94, 6], axis=(0, 1))
    return np.uint8(bg + (fg - bg) * mask[:, :, None])


def donor(kind, item, specs, products, seed):
    key = item["product"]
    options = sorted(
        k
        for k in products
        if k != key and kind in specs[k]["regions"] and k.split("-")[0] != key.split("-")[0]
    )
    # Avoid treating two views of the same EIPICO emblem as a logo change.
    if kind == "logo" and key in {"cetal", "betaderm"}:
        options = [k for k in options if k not in {"cetal", "betaderm"}]
    if not options:
        return None
    other = options[seed % len(options)]
    return region(master(item["source"], other), specs[other], kind)


def examples(item, kind, ref, observed, specs, products):
    """Both members of each controlled pair get identical resampling and blur."""
    seed = int(hashlib.sha256((item["uid"] + kind).encode()).hexdigest()[:8], 16)
    h, w = observed.shape[:2]
    old = specs[item["product"]]["number"] if kind == "dosage" else None
    new = None
    if kind == "dosage":
        font = {
            "train": cv2.FONT_HERSHEY_SIMPLEX,
            "val": cv2.FONT_HERSHEY_COMPLEX,
            "test": cv2.FONT_HERSHEY_DUPLEX,
            "external": cv2.FONT_HERSHEY_TRIPLEX,
            "natural": cv2.FONT_HERSHEY_DUPLEX,
        }[item["split"]]
        new = changed_number(old, seed)
        clean, altered = [render_number(t, observed, font, 3 + seed % 3) for t in (old, new)]
        action = "one_digit"
    elif kind == "typography":
        clean = observed
        if seed % 2:
            shear = 0.37 if (seed // 2) % 2 else -0.37
            matrix = np.float32([[1, shear, -h * shear / 2], [0, 1, 0]])
            altered = cv2.warpAffine(clean, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
            action = "slant"
        else:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            op = cv2.erode if gray(clean).mean() > 128 else cv2.dilate
            altered = op(clean, kernel, iterations=max(1, round(h * 0.038)))
            action = "stroke_weight"
    else:
        other = donor(kind, item, specs, products, seed)
        if other is None:
            return None
        clean = ref
        altered = cv2.resize(other, (w, h), interpolation=cv2.INTER_AREA)
        action = "replace_region"
        if seed % 2:
            if kind == "information":
                # Replace only part of a printed line.
                altered[:, w // 2 :] = clean[:, w // 2 :]
                action = "partial_line"
            else:
                altered = clean.copy()
                altered[:, w // 3 : 2 * w // 3] = np.median(clean, axis=(0, 1))
                action = "missing_section"

    def nuisance(im):
        small = cv2.resize(
            im, (max(6, round(w * 0.82)), max(6, round(h * 0.82))), interpolation=cv2.INTER_AREA
        )
        back = cv2.resize(small, (w, h))
        return cv2.GaussianBlur(back, (3, 3), 0.48 + 0.1 * (seed % 3))

    return nuisance(clean), nuisance(altered), action, new
