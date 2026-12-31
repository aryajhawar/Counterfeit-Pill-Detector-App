"""Tune only proposal selection on unique, single-box Roboflow images."""

import csv
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import cv2
import numpy as np

from package_analysis.models.boundary import choose, proposals
from package_analysis.training.pack_data import COCO, OUT, RAW, ROOT


def overlap(points, box):
    if points is None:
        return 0.0
    a, b = points.min(0), points.max(0)
    c, d = box
    inter = np.maximum(0, np.minimum(b, d) - np.maximum(a, c)).prod()
    return float(inter / ((b - a).prod() + (d - c).prod() - inter))


def run():
    cv2.setNumThreads(1)
    index = ROOT / "data/processed" / COCO
    boxes = defaultdict(list)
    with (index / "annotations.csv").open() as f:
        for r in csv.DictReader(f):
            x, y, w, h = [float(r[k]) for k in ("x", "y", "width", "height")]
            boxes[r["split"], r["image_id"]].append(np.array([[x, y], [x + w, y + h]]))

    def get(r):
        b = boxes[r["split"], r["image_id"]]
        if len(b) == 1 and r["cross_split_duplicate"] == "False":
            im = cv2.imread(str(RAW / COCO / r["path"]))
            proposal = proposals(im)
            return (
                r["split"],
                proposal,
                b[0] * [im.shape[1] / float(r["width"]), im.shape[0] / float(r["height"])],
            )

    with (index / "unique_images.csv").open() as f, ThreadPoolExecutor(4) as pool:
        rows = [r for r in pool.map(get, csv.DictReader(f)) if r]

    def score(weights, split):
        return [overlap(choose(p, weights), b) for s, p, b in rows if s == split]

    weights = max(
        product([0.5, 1], [0.25, 1], [0.2, 0.7], [0, 0.25]),
        key=lambda w: np.mean(score(w, "train")),
    )
    report = {"weights": weights}
    for split in ("train", "valid", "test"):
        v = score(weights, split)
        report[split] = {
            "images": len(v),
            "mean_iou": np.mean(v),
            "iou_50": np.mean(np.array(v) >= 0.5),
        }
    print(report)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "boundary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run()
