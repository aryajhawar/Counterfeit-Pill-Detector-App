"""Blister-specific appearance features and numeric readings."""

from collections import defaultdict
from functools import lru_cache

import cv2
import numpy as np

from package_analysis.models.print_regions import digit_image, discrepancy, gray


def flatten_light(im):
    # A smooth illumination estimate removes slow brightness changes across curved foil.
    g = gray(im).astype(np.float32)
    sigma = np.clip(min(g.shape) / 6, 1.4, 6)
    detail = g - cv2.GaussianBlur(g, (0, 0), sigma)
    scale = cv2.GaussianBlur(detail**2, (0, 0), sigma * 1.5)
    return np.clip(detail / np.sqrt(scale + 36), -3, 3)


def normalized(im):
    return cv2.cvtColor(np.uint8(127 + 40 * flatten_light(im)), cv2.COLOR_GRAY2BGR)


def digit_views(im, expected):
    """Vary aspect ratio for narrow glyphs. Use the reference length, never its digit values."""
    base = digit_image(im)
    body = base[6:-6, 9:-9]
    stretch = max(32, min(205, 36 * len(expected)))
    variants = [base]
    for width in [stretch, round(stretch * 1.34)]:
        panel = cv2.resize(body, (width, 52), interpolation=cv2.INTER_CUBIC)
        variants.append(cv2.copyMakeBorder(panel, 6, 6, 9, 9, cv2.BORDER_CONSTANT, value=255))
    sharpen = cv2.addWeighted(body, 1.8, cv2.GaussianBlur(body, (5, 5), 1.1), -0.8, 0)
    variants.append(
        cv2.copyMakeBorder(
            cv2.resize(sharpen, (stretch, 48)), 8, 8, 9, 9, cv2.BORDER_CONSTANT, value=255
        )
    )
    return variants


@lru_cache(None)
def recognizer(device):
    import easyocr

    engine = easyocr.Reader(["en"], detector=False, verbose=False, gpu=False, quantize=False)
    engine.recognizer = engine.recognizer.to(device).eval()
    return engine


def batch_digits(rows, images, device):
    from easyocr.recognition import get_text

    tiles = []
    indices = []
    for i, (row, (_, im)) in enumerate(zip(rows, images, strict=True)):
        if row["kind"] == "dosage":
            tiles.extend((i, v) for v in digit_views(im, row["expected"]))
            indices.append(i)
    if not tiles:
        return {}
    engine = recognizer(device)
    ignore = "".join(c for c in engine.character if c not in "0123456789.,")
    # Use identical right padding at inference, regardless of neighboring items.
    result = get_text(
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
    )
    readings = defaultdict(list)
    for i, text, confidence in result:
        readings[i].append((text, float(confidence)))
    return {i: combine_digits(readings[i], rows[i]["expected"]) for i in indices}


def combine_digits(results, expected):
    votes = defaultdict(list)
    for text, c in results:
        value = text.replace(",", ".")
        if discrepancy(value, expected) is not None:
            votes[value].append(float(c))
    if not votes:
        return "", 0.0, [0.0] * 6
    text = max(votes, key=lambda k: sum(votes[k]))
    same = [c for v, cs in votes.items() if not discrepancy(v, expected) for c in cs]
    diff = [c for v, cs in votes.items() if discrepancy(v, expected) for c in cs]
    return (
        text,
        sum(votes[text]) / 4,
        [max(a, default=0.0) for a in (same, diff)]
        + [sum(a) / 4 for a in (same, diff)]
        + [len(a) / 4 for a in (same, diff)],
    )


def stroke_features(ref, observed):
    """Measure local correspondence, ink occupancy, edge directions and stroke width."""

    def measures(im):
        g = flatten_light(im)
        h, w = g.shape
        raw = gray(im)
        # Infer polarity from the tails rather than assuming black ink on white.
        lo, hi = np.percentile(raw, [4, 96])
        if np.median(raw) - lo > hi - np.median(raw):
            g = -g
        mask = np.uint8(g > 0.65)
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        width = np.percentile(dist[mask > 0], 85) if mask.any() else 0
        x = cv2.Sobel(g, -1, 1, 0)
        y = cv2.Sobel(g, -1, 0, 1)
        strength, theta = cv2.cartToPolar(x, y)
        bins = np.rint(theta * (18 / np.pi)).astype(int) % 18
        hist = np.bincount(bins.ravel(), weights=strength.ravel(), minlength=18)
        hist /= hist.sum() + 1e-6
        summary = [
            width / h,
            mask.mean(),
            np.mean(g > 1.35),
            np.mean(g < -0.65),
            np.mean(np.abs(g)),
            hist[0],
            hist[9],
            hist[[1, 2, 16, 17]].sum(),
            np.max(hist),
            np.linalg.norm(hist),
            np.mean(np.diff(mask.astype(float), axis=1) != 0),
        ]
        return cv2.resize(g, (144, 48), interpolation=cv2.INTER_AREA), np.array(summary), hist

    a, base, ha = measures(ref)
    b, query, hb = measures(observed)
    # Independent, bounded translation per tile accounts for curvature within a printed line.
    padded = cv2.copyMakeBorder(b, 4, 4, 4, 4, cv2.BORDER_REFLECT)
    values = []
    for y in (0, 24):
        for x in range(0, 144, 24):
            block = a[y : y + 24, x : x + 24]
            if block.std() > 0.05:
                values.append(
                    cv2.matchTemplate(
                        padded[y : y + 32, x : x + 32], block, cv2.TM_CCOEFF_NORMED
                    ).max()
                )
    values = np.array(values or [0.0])
    return [
        *query,
        *np.abs(query - base),
        np.abs(ha - hb).sum(),
        values.mean(),
        values.std(),
        values.min(),
        np.median(values),
    ]


def predict_head(x, head):
    """Evaluate exported boosted decision trees without executable pickle data."""
    values = np.asarray(x, dtype=np.float32)[:, head["columns"]]
    if not np.isfinite(values).all():
        raise ValueError("Invalid features")
    total = np.full(len(values), head["bias"], dtype=float)
    idx = np.arange(len(values))
    for t in head["trees"]:
        left, right, feature, cut, leaf = map(np.asarray, t)
        node = np.zeros(len(values), dtype=int)
        while True:
            active = idx[left[node] >= 0]
            if not len(active):
                break
            j = node[active]
            test = values[active, feature[j]].astype(float) <= cut[j]
            node[active] = np.where(test, left[j], right[j])
        total += leaf[node]
    return 1 / (1 + np.exp(-np.clip(total, -50, 50)))


def predict(rows, x, model):
    if len(x) != len(rows):
        raise ValueError("Feature count mismatch")
    values = np.full(len(rows), np.nan)
    for kind, head in model["heads"].items():
        idx = [i for i, r in enumerate(rows) if r["kind"] == kind]
        if idx:
            values[idx] = predict_head(x[idx], head)
    if not np.isfinite(values).all():
        raise ValueError("Unsupported field")
    return values


def flagged(row, score, model):
    return bool(score > model["heads"][row["kind"]]["threshold"])


def decision(rows, scores, model, spec):
    """Any alarm triggers review. Missing or unresolved strength fields cannot pass."""
    fields = {}
    for row, score in zip(rows, scores, strict=True):
        kind = row["kind"]
        info = dict(
            score=float(score),
            threshold=model["heads"][kind]["threshold"],
            review=flagged(row, score, model),
        )
        if kind == "dosage":
            same = discrepancy(row["read"], row["expected"]) is False
            info.update(
                expected=row["expected"],
                reference_unit=spec["unit"],
                read=row["read"] or None,
                vote_support=float(row["confidence"]),
                confirmed=bool(same and float(row["confidence"]) >= 0.5),
            )
        fields[kind] = info
    missing = sorted(set(spec["regions"]) - set(fields))
    flags = [k for k, v in fields.items() if v["review"]]
    if flags:
        result = "Review"
    elif not fields or missing or not fields.get("dosage", {}).get("confirmed", True):
        result = "Inconclusive"
    else:
        result = "No visual discrepancy detected"
    return dict(
        result=result, fields=fields, missing=missing, flagged=flags, authenticity="undetermined"
    )
