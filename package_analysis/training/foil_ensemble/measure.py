"""Measure all patches without supplying edit types, class labels or product IDs to the expert."""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from package_analysis.models.foil_evidence import details
from package_analysis.training.foil_ensemble.data import WORK, patches


def measure(item):
    r, a, b = item
    return details(a, b, r["kind"])


def main():
    cv2.setNumThreads(1)
    WORK.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "external", "holdout", "alternate"):
        with ThreadPoolExecutor(4) as pool:
            x = np.stack(list(pool.map(measure, patches(split))))
        if not np.isfinite(x).all():
            raise ValueError("Invalid local descriptors")
        np.save(WORK / (split + "_detail.npy"), x)
        print(split, x.shape, flush=True)


if __name__ == "__main__":
    main()
