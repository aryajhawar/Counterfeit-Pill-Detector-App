"""Build a reproducible mobile gallery and an independent blister benchmark."""

import csv
import hashlib
import io
import random
import zipfile
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
CACHE = ROOT / "data/processed/verification"
OUT = ROOT / "evaluation/verification"
COCO = "roboflow/counterfeit_med_detection_v1"


def inventory(z, source):
    groups = defaultdict(list)
    if source == "mobile":
        with (ROOT / "data/labels.csv").open() as f:
            labels = {r["filename"].lower(): r["package_id"] for r in csv.DictReader(f)}
        for name in z.namelist():
            key = Path(name).name.lower()
            if key in labels:
                groups[labels[key]].append(name)
        if len(labels) != sum(map(len, groups.values())):
            raise ValueError("Check mobile archive coverage")
    else:
        for name in z.namelist():
            if "/raw/" in name and name.lower().endswith((".jpg", ".png", ".jpeg")):
                groups[name.split("/")[-2]].append(name)
    return groups


def build(source):
    if source not in {"mobile", "pharmassist"}:
        raise ValueError("Unknown dataset")
    path = RAW / ("mobile_3.zip" if source == "mobile" else "pharmassist/raw_v1.zip")
    target = CACHE / source
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as z:
        groups = inventory(z, source)
        products = sorted(set(groups) - {"lamifen"})
        random.Random(42).shuffle(products)
        rows, seen = [], {}
        for key, names in sorted(groups.items()):
            if source == "mobile":
                split = (
                    "val" if key in products[:3] else "test" if key in products[3:6] else "train"
                )
                refs = {p for p in names if Path(p).name[0].isdigit()} or {min(names)}
            else:
                split = "external"
                names = sorted(names, key=lambda p: hashlib.sha256(p.encode()).digest())[:10]
                refs = set(names[:5])
            for name in sorted(names):
                raw = z.read(name)
                im = Image.open(io.BytesIO(raw))
                w, h = im.size
                model = str(im.getexif().get(272, "")).strip().rstrip("\x00")
                im.draft("RGB", (800, 800))
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((1024, 1024))
                uid = hashlib.sha256(im.tobytes()).hexdigest()
                if uid in seen:
                    if key != seen[uid]:
                        raise ValueError(f"Two labels for {name}")
                    continue
                seen[uid] = key
                im.save(target / (uid + ".jpg"), quality=94)
                rows.append(
                    dict(
                        uid=uid,
                        source=source,
                        product=key,
                        split=split,
                        role="ref" if name in refs else "query",
                        name=Path(name).name,
                        width=w,
                        height=h,
                        size=len(raw),
                        camera=model,
                    )
                )
            print(key, split, len(rows), flush=True)
    with (target / "manifest.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def manifest(source):
    with (CACHE / source / "manifest.csv").open() as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    import sys

    build(sys.argv[1])
