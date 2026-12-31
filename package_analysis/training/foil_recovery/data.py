"""Additional enrollment is restricted to original non-query references."""

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import cv2
import numpy as np

from package_analysis.models.pack_interior import interior
from package_analysis.training.foil.data import CACHE, REGIONS
from package_analysis.training.foil.data import OUT as PRIOR
from package_analysis.training.pack_data import manifest
from package_analysis.training.print_audit.registration import describe, master

OUT = PRIOR.parent / "foil_recovery"
WORK = CACHE / "recovery"


def records():
    with (PRIOR / "alignments.csv").open() as f:
        return list(csv.DictReader(f))


@lru_cache(None)
def gallery():
    specs = json.loads(REGIONS.read_text())
    queries = {r["uid"] for r in records()}
    result = {k: [s["uid"]] for k, s in specs.items()}
    for r in manifest("pharmassist"):
        k = r["product"]
        if (
            k in specs
            and r["role"] == "ref"
            and r["uid"] not in queries
            and r["uid"] != specs[k]["uid"]
        ):
            result[k].append(r["uid"])
    return result


@lru_cache(72)
def reference(key, index):
    if index == 0:
        return master("foil", key)
    return cv2.imread(str(CACHE / "pharmassist" / (gallery()[key][index] + "_crop.jpg")))


@lru_cache(72)
def descriptors(key, index):
    return describe(reference(key, index))


def fit(query, key, index):
    if query is None or descriptors(key, index) is None:
        return None
    p, x = query
    q, y = descriptors(key, index)
    if min(len(x), len(y)) < 12:
        return None
    pairs = cv2.BFMatcher().knnMatch(y, x, k=2)
    matches = {}
    for a, b in pairs:
        if a.distance < 0.79 * b.distance and a.distance < matches.get(a.trainIdx, (1,))[0]:
            matches[a.trainIdx] = (a.distance, a.queryIdx)
    if len(matches) < 12:
        return None
    src = q[[i for d, i in matches.values()]]
    dst = p[list(matches)]
    h, w = reference(key, index).shape[:2]
    H, mask = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 3.5, maxIters=3500)
    if H is None or not np.isfinite(H).all():
        return None
    pts = src[mask.ravel() > 0]
    cover = cv2.contourArea(cv2.convexHull(pts)) / (h * w) if len(pts) > 3 else 0
    if len(pts) < 12 or cover < 0.065:
        return None
    quad = cv2.perspectiveTransform(np.float32([[[0, 0], [w, 0], [w, h], [0, h]]]), H)[0]
    if not cv2.isContourConvex(quad) or cv2.contourArea(quad, oriented=True) <= 0:
        return None
    sides = np.linalg.norm(quad - np.roll(quad, 1, axis=0), axis=1)
    if min(sides / np.roll(sides, 2)) < 0.35:
        return None
    return len(pts), cover, H


def photo(row):
    base = CACHE / "v2" if row["source"] == "extra" else CACHE
    return cv2.imread(str(base / row["source"] / (row["uid"] + ".jpg")))


def scan(row):
    key = row["product"]
    data = describe(interior(photo(row)))
    hits = {}
    for j in range(len(gallery()[key])):
        info = fit(data, key, j)
        if info:
            n, c, H = info
            hits[str(j)] = [n, c, H.tolist()]
    return row["uid"], hits


def main():
    cv2.setNumThreads(1)
    WORK.mkdir(exist_ok=True, parents=True)
    gallery()
    failed = [r for r in records() if r["aligned"] == "0" and r["split"] in ("external", "holdout")]
    with ThreadPoolExecutor(4) as pool:
        fits = dict(pool.map(scan, failed))
    (WORK / "matches.json").write_text(json.dumps(fits))
    for key in sorted({r["product"] for r in failed}):
        rows = [r for r in failed if r["product"] == key]
        print(key, len(rows), [sum(str(i) in fits[r["uid"]] for r in rows) for i in range(5)])


if __name__ == "__main__":
    main()
