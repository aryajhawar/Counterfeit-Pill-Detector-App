"""Local package consistency checks against an enrolled gallery of research images."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from package_analysis.metadata_extraction import review, text_scores
from package_analysis.models.boundary import canvas, cutout
from package_analysis.reference_matching import assess, fuse, product_max, similarity
from package_analysis.training.pack_data import CACHE, OUT, manifest
from package_analysis.training.pack_features import artwork, describe, embed, encoder


def read_photo(path):
    with Image.open(path, formats=("JPEG", "PNG", "WEBP")) as image:
        if (
            min(image.size) < 96
            or image.width * image.height > 32_000_000
            or getattr(image, "is_animated", False)
        ):
            raise ValueError("Use a still package image, at least 96 px per side and up to 32 MP")
        image.draft("RGB", (800, 800))
        im = ImageOps.exif_transpose(image).convert("RGB")
        im.thumbnail((1024, 1024))
        return cv2.imdecode(
            cv2.imencode(".jpg", np.asarray(im)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 94])[1],
            cv2.IMREAD_COLOR,
        )


class Gallery:
    def __init__(self, source):
        cv2.setNumThreads(1)
        torch.set_num_threads(2)
        rows = manifest(source)
        folder = CACHE / source
        ids = [i for i, r in enumerate(rows) if r["role"] == "ref"]
        self.labels = np.array([rows[i]["product"] for i in ids])
        self.products = np.unique(self.labels)
        with np.load(folder / "features.npz") as f:
            if list(f["uid"]) != [r["uid"] for r in rows]:
                raise ValueError("Stale gallery")
            self.features = f["x"][ids, 0]
        self.model = dict(np.load(OUT / "selected.npz"))
        self.weights = json.loads((OUT / "boundary.json").read_text())["weights"]
        text = {
            r["uid"]: r for r in map(json.loads, (folder / "text.jsonl").read_text().splitlines())
        }
        self.refs = [text[rows[i]["uid"]] for i in ids]
        self.points = [
            describe(cv2.imread(str(folder / (rows[i]["uid"] + "_crop.jpg")))) for i in ids
        ]
        self.net, self.device = encoder()

    def compare(self, images):
        with TemporaryDirectory() as folder:
            crops, paths, geometry = [], [], []
            for i, image in enumerate(images):
                crop, _, ok = cutout(image, self.weights)
                p = Path(folder) / f"{i}.jpg"
                cv2.imwrite(str(p), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                crops.append(cv2.imread(str(p)))
                paths.append(str(p))
                geometry.append(ok)
            output = subprocess.run(
                [CACHE / "read_all"],
                input="".join(p + "\n" for p in paths),
                text=True,
                check=True,
                capture_output=True,
                timeout=60 + 5 * len(paths),
            )
            text = list(map(json.loads, output.stdout.splitlines()))
        features = embed(self.net, self.device, [canvas(c) for c in crops])
        visual = similarity(features, self.features, self.model)
        local = artwork([describe(c) for c in crops], self.points)
        printed = text_scores(text, self.refs)
        v, a, t = [product_max(s, self.labels, self.products) for s in (visual, local, printed)]
        return fuse(v, a, t, self.model), text, geometry, (v, a, t)

    def verify(self, image, claim):
        if claim not in self.products:
            return dict(
                result="Inconclusive", reason="Unenrolled product", authenticity="undetermined"
            )
        scores, text, geometry, parts = self.compare([image])
        idx = list(self.products).index(claim)
        threshold = float(self.model["threshold"])
        printing = review(text[0], [r for k, r in zip(self.labels, self.refs) if k == claim], claim)
        return dict(
            claim=claim,
            closest=self.products[scores[0].argmax()],
            result=assess(scores[0, idx], threshold, geometry[0]),
            localized=geometry[0],
            score=float(scores[0, idx]),
            threshold=threshold,
            evidence={k: float(p[0, idx]) for k, p in zip(("resnet", "artwork", "ocr"), parts)},
            printing=printing,
            authenticity="undetermined",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--claim", required=True)
    parser.add_argument("--gallery", choices=["mobile", "pharmassist"], default="mobile")
    args = parser.parse_args()
    print(json.dumps(Gallery(args.gallery).verify(read_photo(args.image), args.claim), indent=2))
