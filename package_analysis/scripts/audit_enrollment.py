"""Look for nearly identical framing across references and queries without relabeling."""

import json

import cv2
import numpy as np

from package_analysis.training.pack_data import CACHE, OUT, manifest


def phash(image):
    gray = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA)
    coeffs = cv2.dct(gray.astype("float32"))[:8, :8].flatten()[1:]
    return coeffs > np.median(coeffs)


def audit(source, split):
    rows = manifest(source)
    wanted = [r for r in rows if r["role"] == "ref" or r["split"] == split]
    hashes = np.stack(
        [phash(cv2.imread(str(CACHE / source / (r["uid"] + ".jpg")), 0)) for r in wanted]
    )
    ref = np.array([r["role"] == "ref" for r in wanted])
    distance = (hashes[~ref, None, :] != hashes[ref][None, :, :]).sum(2).min(1)
    return dict(
        queries=len(distance),
        min_distance=int(distance.min()),
        at_most_four_bits=int((distance <= 4).sum()),
        at_most_eight_bits=int((distance <= 8).sum()),
    )


if __name__ == "__main__":
    report = {s: audit(s, p) for s, p in (("mobile", "test"), ("pharmassist", "external"))}
    print(report)
    (OUT / "enrollment.json").write_text(json.dumps(report, indent=2) + "\n")
