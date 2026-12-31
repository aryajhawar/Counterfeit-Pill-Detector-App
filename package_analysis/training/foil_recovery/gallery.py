"""Secondary printed faces with annotated regions. Never use a query as a reference."""

import json

import cv2
import numpy as np

from package_analysis.models.pack_interior import interior
from package_analysis.models.print_regions import gray
from package_analysis.training.foil_recovery.data import (
    OUT,
    REGIONS,
    fit,
    gallery,
    reference,
)
from package_analysis.training.print_audit.registration import bounds, describe

# Reference ordinal after the primary, rotation, type, line, number, logo.
# The original image axes use a 480 x 240 grid after rotation.
ADDITIONAL = {
    "Dolo-650": [
        (1, 1, (15, 184, 44, 228), (142, 199, 302, 213), (16, 184, 43, 205), None),
        (2, 1, (23, 14, 52, 59), (161, 193, 310, 207), (23, 14, 51, 36), None),
        (3, 1, (0, 177, 19, 219), (138, 193, 290, 206), (0, 177, 19, 197), None),
    ],
    "Redotil": [
        (2, 3, (74, 123, 122, 132), (68, 110, 205, 119), (83, 117, 108, 124), (194, 105, 271, 116)),
        (3, 3, (29, 148, 96, 158), (32, 132, 188, 141), (45, 139, 75, 149), (174, 120, 271, 133)),
    ],
    "M-Strong": [(3, 2, (50, 165, 118, 179), (47, 140, 237, 166), None, (202, 78, 243, 115))],
    "Udapa-Trio": [
        (2, 2, (15, 96, 84, 118), (104, 50, 260, 76), (228, 70, 251, 87), (302, 19, 338, 43)),
        (
            3,
            0,
            (29, 210, 101, 232),
            (108, 170, 238, 192),
            (186, 190, 214, 211),
            (265, 151, 313, 177),
        ),
    ],
    "Tayo60k": [(4, 0, (23, 113, 95, 129), (22, 97, 111, 116), None, None)],
    "Gluxit10": [(2, 2, (9, 0, 92, 22), (18, 122, 279, 163), (282, 116, 320, 150), None)],
    "Bifilac": [(4, 0, (163, 103, 290, 128), (83, 130, 263, 149), None, None)],
    "Montair": [
        (3, 0, (29, 194, 118, 220), (35, 167, 295, 202), (330, 174, 348, 204), (36, 119, 90, 143))
    ],
    "Allegra": [(1, 2, (168, 113, 212, 125), (169, 127, 265, 136), (316, 105, 333, 116), None)],
}
# This secondary pack displays a different strength. Keep both label readings visible.
VARIANT_NUMBERS = {("Allegra", 1): "120"}


def templates():
    specs = json.loads(REGIONS.read_text())
    result = {}
    for key, items in ADDITIONAL.items():
        result[key] = {}
        for j, t, title, line, digit, mark in items:
            regions = dict(typography=title, information=line, dosage=digit, logo=mark)
            regions = {k: v for k, v in regions.items() if v}
            if set(regions) != set(specs[key]["regions"]):
                raise ValueError("Required field missing")
            result[key][str(j)] = dict(
                uid=gallery()[key][j],
                rotate=t,
                regions=regions,
                number=VARIANT_NUMBERS.get((key, j), specs[key]["number"]),
                unit=specs[key]["unit"],
                turn_number=3 if key == "Dolo-650" else 0,
            )
    return result


def anchor(key, index, spec):
    return np.rot90(reference(key, int(index)), spec["rotate"]).copy()


def patch(im, spec, kind):
    x, y, u, v = bounds(spec, kind, im.shape)
    out = im[y:v, x:u]
    turn = spec["turn_number"] if kind in ("dosage", "typography") else 0
    return np.rot90(out, turn).copy()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "references.json").write_text(json.dumps(templates(), indent=2) + "\n")


def match_alternate(image, key, candidates, hits=None):
    """Rank by geometry alone. The classifier never gets to choose a preferred outcome."""
    source = interior(image)
    if hits is None:
        desc = describe(source)
        hits = {i: fit(desc, key, int(i)) for i in candidates}
    choices = []
    for idx, spec in candidates.items():
        if spec["uid"] != gallery()[key][int(idx)]:
            raise ValueError("Reference order changed")
        info = hits.get(idx)
        if not info:
            continue
        n, coverage, transform = info
        H = np.asarray(transform)
        h, w = reference(key, int(idx)).shape[:2]
        corners = np.float32([[[0, 0], [w, 0], [w, h], [0, h]]])
        area = cv2.contourArea(cv2.perspectiveTransform(corners, H)[0])
        if area >= 0.02 * source.shape[0] * source.shape[1]:
            choices.append((n * coverage**0.5, idx, n, H))
    if not choices:
        return None
    _, idx, n, H = max(choices, key=lambda t: t[0])
    spec = candidates[idx]
    target = anchor(key, idx, spec)
    h, w = reference(key, int(idx)).shape[:2]

    def warp(src):
        return np.rot90(
            cv2.warpPerspective(src, H, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP),
            spec["rotate"],
        ).copy()

    observed = warp(source)
    mask = warp(np.full(source.shape[:2], 255, np.uint8))
    pairs = {}
    # Estimate the source footprint even on foreshortened panels.
    yy, xx = np.indices((h, w), dtype=np.float32)
    grid = np.rot90(np.dstack([xx, yy]), spec["rotate"])
    for kind in spec["regions"]:
        poly = patch(grid, spec, kind)
        quad = np.float32([poly[0, 0], poly[0, -1], poly[-1, -1], poly[-1, 0]])
        pts = cv2.perspectiveTransform(quad[None], H)[0]
        if np.min(np.linalg.norm(pts - np.roll(pts, 1, axis=0), axis=1)) < 6:
            continue
        if (patch(mask, spec, kind) > 250).mean() < 0.96:
            continue
        im = patch(observed, spec, kind)
        if min(im.shape[:2]) < 5 or gray(im).std() < 2:
            continue
        pairs[kind] = (patch(target, spec, kind), im)
    return idx, n, spec, pairs
