"""Frozen model audit. Replace the estimated background before rerunning localization."""

import json

import cv2
import numpy as np

from package_analysis.pipeline import Gallery
from package_analysis.training.pack_data import CACHE, OUT
from package_analysis.training.train_verification import claims, load, metrics, scores


def change(image, mask, seed):
    rng = np.random.default_rng(seed)
    bg = rng.integers(0, 256, (4, 4, 3), dtype=np.uint8)
    changed = cv2.resize(bg, image.shape[:2][::-1], interpolation=cv2.INTER_CUBIC)
    changed[mask > 0] = image[mask > 0]
    return changed


def audit(source, split):
    data = load(source)
    gallery = Gallery(source)
    use = data.split[data.q] == split
    paths = [str(CACHE / source / data.rows[i]["uid"]) for i in data.q[use]]
    images = [
        change(cv2.imread(p + ".jpg"), cv2.imread(p + "_mask.png", 0), i + 432)
        for i, p in enumerate(paths)
    ]
    fresh, _, ok, _ = gallery.compare(images)
    model = gallery.model
    base = scores(data, model)[use]
    truth = data.truth[use]
    _, _, wrong = claims(base, truth)
    index = np.arange(len(truth))[:, None]
    check = np.column_stack((truth, wrong))
    t = float(model["threshold"])
    return dict(
        metrics(fresh, truth, t),
        localized=sum(ok),
        same_prediction=float((base.argmax(1) == fresh.argmax(1)).mean()),
        same_claim_decision=float(((base[index, check] >= t) == (fresh[index, check] >= t)).mean()),
    )


if __name__ == "__main__":
    results = {}
    for source, split in (("mobile", "test"), ("pharmassist", "external")):
        results[source] = audit(source, split)
        print(source, results[source], flush=True)
    (OUT / "replacement.json").write_text(json.dumps(results, indent=2) + "\n")
