"""Map a phone image onto an annotated reference using independent print landmarks."""

import csv
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import cv2
import numpy as np

from package_analysis.models.pack_interior import interior
from package_analysis.training.pack_data import CACHE, manifest
from package_analysis.training.print_audit.annotations import CATALOG, WORK, catalog


@lru_cache(None)
def master(source, key):
    if source == "foil":
        spec = json.loads((CATALOG.parent / "foil_regions.json").read_text())[key]
        source = "pharmassist"
    else:
        spec = catalog()[source][key]
    path = CACHE / source / (spec["uid"] + "_crop.jpg")
    return np.rot90(cv2.imread(str(path)), spec["rotate"]).copy()


def bounds(spec, kind, shape):
    h, w = shape[:2]
    return np.rint(np.array(spec["regions"][kind]) * ([w / 480, h / 240] * 2)).astype(int)


def describe(im):
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0).apply(gray)
    keys, desc = cv2.SIFT_create(nfeatures=2400, contrastThreshold=0.018).detectAndCompute(
        gray, None
    )
    if desc is None:
        return None
    return np.float32([k.pt for k in keys]), np.sqrt(desc / (1e-8 + desc.sum(1, keepdims=True)))


@lru_cache(None)
def landmarks(source, key):
    return describe(master(source, key))


def align(im, source, key):
    """A failed fit is an abstention. Never force a match to an unrelated panel."""
    target = master(source, key)
    h, w = target.shape[:2]
    src = interior(im)
    data = describe(src)
    if data is None or landmarks(source, key) is None:
        return None, 0
    a, x = data
    b, y = landmarks(source, key)
    if len(y) < 2:
        return None, 0
    matches = cv2.BFMatcher().knnMatch(x, y, k=2)
    pairs = {}
    for m, n in matches:
        if m.distance < 0.80 * n.distance and m.distance < pairs.get(m.trainIdx, (2,))[0]:
            pairs[m.trainIdx] = (m.distance, m.queryIdx)
    if len(pairs) < 9:
        return None, 0
    check = a[[i for _, i in pairs.values()]]
    template = b[list(pairs)]
    H, mask = cv2.findHomography(template, check, cv2.USAC_MAGSAC, 4, maxIters=3000)
    if H is None or not np.isfinite(H).all():
        return None, 0
    inliers = template[mask.ravel() > 0]
    n = len(inliers)
    if n < 9 or cv2.contourArea(cv2.convexHull(inliers)) < 0.045 * w * h:
        return None, n
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    quad = cv2.perspectiveTransform(corners[None], H)[0]
    if (
        not cv2.isContourConvex(quad)
        or cv2.contourArea(quad, oriented=True) < 0.02 * src.shape[0] * src.shape[1]
    ):
        return None, n
    flags = cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR
    warp = cv2.warpPerspective(src, H, (w, h), flags=flags)
    support = cv2.warpPerspective(np.full(src.shape[:2], 255, np.uint8), H, (w, h), flags=flags)
    return (warp, support, H), n


def inputs():
    variants = json.loads((CATALOG.parent / "print_variants.json").read_text())
    for source, products in catalog().items():
        for r in manifest(source):
            key = variants.get(r["uid"], r["product"])
            if r["role"] == "query" and key in products:
                # Hold out the entire families for separate wrong-strength challenges.
                split = "natural" if key.startswith(("diclac-", "diflucan-")) else r["split"]
                yield dict(r, product=key, split=split)


def prepare(row):
    source, key, uid = [row[k] for k in ("source", "product", "uid")]
    im = cv2.imread(str(CACHE / source / (uid + ".jpg")))
    result, n = align(im, source, key)
    if result is not None:
        warp, support, H = result
        np.savez(WORK / (uid + ".npz"), warp=warp, support=support, H=H)
    return dict(
        uid=uid,
        source=source,
        product=key,
        split=row["split"],
        aligned=int(result is not None),
        inliers=n,
    )


def main():
    WORK.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(prepare, inputs()))
    print(Counter((r["split"], r["aligned"]) for r in rows))
    print(Counter(r["product"] for r in rows if not r["aligned"]))
    with (WORK / "alignments.csv").open("w") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
