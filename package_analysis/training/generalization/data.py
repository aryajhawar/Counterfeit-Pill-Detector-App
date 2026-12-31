"""Preserve the original test and reference IDs. Additional enrollment is a separate benchmark."""

import csv
import hashlib
import io
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageOps

from package_analysis.scripts.audit_enrollment import phash
from package_analysis.training.pack_data import CACHE, RAW, ROOT, inventory, manifest

WORK = CACHE / "v2"
REPORT = ROOT / "evaluation/generalization"


def rows_for(source):
    if source == "extra":
        with (WORK / "extra/manifest.csv").open() as stream:
            return list(csv.DictReader(stream))
    if source in ("mobile", "pharmassist"):
        return manifest(source)
    raise ValueError("Unknown image set")


def path_for(row):
    parent = WORK if row["source"] == "extra" else CACHE
    return parent / row["source"] / (row["uid"] + ".jpg")


def enroll():
    existing = rows_for("pharmassist")
    used = {r["name"] for r in existing}
    ids = {r["uid"] for r in existing}
    target = WORK / "extra"
    target.mkdir(exist_ok=True, parents=True)
    rows = []
    with zipfile.ZipFile(RAW / "pharmassist/raw_v1.zip") as z:
        groups = inventory(z, "pharmassist")
        for product, paths in sorted(groups.items()):
            for name in sorted(paths):
                if name.rsplit("/", 1)[1] in used:
                    continue
                im = Image.open(io.BytesIO(z.read(name)))
                im.draft("RGB", (800, 800))
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((1024, 1024))
                uid = hashlib.sha256(im.tobytes()).hexdigest()
                if uid in ids:
                    continue
                ids.add(uid)
                im.save(target / (uid + ".jpg"), quality=94)
                rows.append(
                    dict(uid=uid, source="extra", product=product, role="ref", split="extra")
                )
            print(product, len(rows), flush=True)
    REPORT.mkdir(exist_ok=True, parents=True)
    if len(rows) != 1520 or len(set(r["product"] for r in rows)) != 53:
        raise ValueError("Unexpected archive contents")
    for p in [target / "manifest.csv", REPORT / "extra.csv"]:
        with p.open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def photo(row):
    return cv2.imread(str(path_for(row)))


def holdout(rows):
    """Audit near duplicates after freezing enrollment. No metric chooses any images."""
    queries = [r for r in rows if r["role"] == "query"]
    refs = [r for r in rows if r["role"] == "ref"]

    def hashes(items):
        return np.stack([phash(cv2.imread(str(path_for(r)), 0)) for r in items])

    d = (hashes(queries)[:, None] != hashes(refs)[None, :]).sum(-1).min(1)
    return d


if __name__ == "__main__":
    enroll()
