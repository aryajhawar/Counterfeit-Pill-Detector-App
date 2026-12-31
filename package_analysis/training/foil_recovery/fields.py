"""Cache the new comparisons on the frozen, previously published field pairs."""

import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from package_analysis.models.foil_motion import extra
from package_analysis.training.foil.features import generate
from package_analysis.training.foil.train import load
from package_analysis.training.foil_recovery.data import REGIONS, WORK, records


def patches(split):
    specs = json.loads(REGIONS.read_text())
    for row in records():
        if row["split"] == split and int(row["aligned"]):
            yield from generate(row, specs)


def build():
    cv2.setNumThreads(1)
    WORK.mkdir(exist_ok=True, parents=True)
    for split in ("train", "val", "external", "holdout"):
        rows, x = load(split)
        images = []
        for row, (meta, a, b) in zip(rows, patches(split), strict=True):
            if any(row[k] != meta[k] for k in meta):
                raise ValueError("Changed field order")
            images.append((a, b))
        with ThreadPoolExecutor(3) as pool:
            z = np.array(list(pool.map(lambda pair: extra(*pair), images)))
        if not np.isfinite(z).all():
            raise ValueError("Nonfinite features")
        print(split, z.shape, flush=True)
        np.save(WORK / (split + ".npy"), z)


if __name__ == "__main__":
    build()
