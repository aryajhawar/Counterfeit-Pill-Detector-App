"""Recreate the small published-example benchmark. Do not use as a verified manifest."""
import argparse
import csv
import hashlib
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/authenticity_sources"
OUTPUT = ROOT / "data/processed/published_pills"
SOURCES = ROOT / "data/annotations/published_pill_sources.csv"
FIGURE = "friedman_2023.pdf"
FIGURE_HASH = "c68aec895787cf058a1f71bfde03f86ffdd07fd1247eb996a1152358f27ee1bb"


def inputs(download):
    RAW.mkdir(parents=True, exist_ok=True)
    with SOURCES.open() as stream:
        for row in csv.DictReader(stream):
            dest = RAW / row["file"]
            if not dest.exists() and download:
                with urlopen(row["url"], timeout=60) as response:
                    contents = response.read(10_000_000)
                if hashlib.sha256(contents).hexdigest() != row["sha256"]:
                    raise ValueError(f"Source changed, review coordinates before use: {dest}")
                dest.write_bytes(contents)
            if hashlib.sha256(dest.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"Source checksum mismatch: {dest}")
    # The PDF stores the original JPEG without recompression.
    document = (RAW / FIGURE).read_bytes()
    start = 0
    while (start := document.find(b"\xff\xd8\xff", start)) != -1:
        end = document.find(b"\xff\xd9", start)
        if end < 0:
            break
        jpg = document[start:end+2]
        if hashlib.sha256(jpg).hexdigest() == FIGURE_HASH:
            return cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        start += 3
    raise ValueError("Could not locate the reviewed Fig. 3 JPEG")


# Each tuple is (center x, center y, horizontal radius, vertical radius, optional angle).
# Inset the outlines to exclude the color-coded table, text, rulers and watermarks.
# Friedman et al., Drug and Alcohol Dependence 249 (2023), Fig. 3, CC BY 4.0.
STUDY = [
    ("alprazolam", 0, (138,116,79,20), (386,114,84,22)),
    ("amphetamine", 0, (127,298,59,59), (375,296,57,57)),
    ("amphetamine", 0, (133,467,47,47), (390,466,48,47)),
    ("amphetamine", 0, (134,621,49,45), (391,613,51,43)),
    ("amphetamine", 1, (624,299,64,62), (871,300,65,62)),
    ("amphetamine", 1, (623,468,76,56), (871,461,71,53)),
    ("amphetamine", 1, (625,614,70,71), (872,609,70,68)),
    ("oxycodone", 0, (127,813,44,46), (376,808,38,39)),
    ("oxycodone", 0, (127,923,52,53), (376,923,52,52)),
    ("oxycodone", 0, (128,1043,50,52), (375,1033,44,43)),
    ("oxycodone", 0, (128,1155,46,47), (376,1154,46,46)),
    ("oxycodone", 1, (625,806,37,39), (872,800,34,34)),
    ("oxycodone", 1, (625,919,48,48), (873,921,51,51)),
    ("oxycodone", 1, (635,1043,38,32), (889,1046,35,32)),
]

# Agency photo IDs are image identifiers, never specimen IDs. A montage can
# depict two different physical pills. No reuse of the other collection shots.
AGENCY = [
    ("dea", "alprazolam", 0, "51126868850", (536,437,296,78,4), "51126868950", (507,363,356,92)),
    ("dea", "alprazolam", 1, "51125806979", (507,445,359,95), "51126057896", (522,400,308,81)),
    ("dea", "oxycodone", 0, "51125807164", (381,506,115,115), "51125807164", (733,506,113,116)),
    ("dea", "oxycodone", 1, "51126057206", (414,373,211,219), "51126057141", (419,393,228,226)),
    ("fda", "amphetamine", 0, "7296764454", (48,46,26,26), "7296764454", (148,46,24,24)),
    ("fda", "amphetamine", 1, "7296764626", (425,152,41,49), "7296764626", (666,140,41,49)),
]


def face(image, box):
    """Apply the same geometric mask to both classes of each shape."""
    x, y, rx, ry, *angle = box
    if angle:
        matrix = cv2.getRotationMatrix2D((x, y), angle[0], 1)
        image = cv2.warpAffine(image, matrix, image.shape[1::-1])
    crop = image[y-ry:y+ry, x-rx:x+rx].copy()
    if crop.shape != (2*ry, 2*rx, 3):
        raise ValueError(f"Invalid region {box}")
    yy, xx = np.ogrid[-ry:ry, -rx:rx]
    # Rounded ends on elongated tablets, ellipses otherwise.
    flat = rx-ry if rx > 2*ry else 0
    inside = (np.maximum(abs(xx+.5)-flat, 0)/(rx-flat))**2 + ((yy+.5)/ry)**2 <= 1
    crop[~inside] = 0
    scale = 208 / max(crop.shape[:2])
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    h, w = crop.shape[:2]
    out = np.zeros((224, 224, 3), np.uint8)
    i, j = (224-h)//2, (224-w)//2
    out[i:i+h, j:j+w] = crop
    return out


def prepare(download=False):
    figure = inputs(download)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    rows, seen = [], set()

    def add(source, product, target, views):
        key = f"example_{len(rows)+1:02d}"
        files = []
        for side, (filename, box) in zip(("a", "b"), views):
            image = figure if filename == FIGURE else cv2.imread(str(RAW / filename))
            crop = face(image, box)
            digest = hashlib.sha256(crop.tobytes()).digest()
            if digest in seen:
                raise ValueError("Repeated view")
            seen.add(digest)
            path = OUTPUT / f"{key}_{side}.png"
            if not cv2.imwrite(str(path), crop):
                raise OSError(path)
            files.append(path.name)
        label = "counterfeit" if target else ("presumed_authentic" if source == "study" else "agency_authentic")
        rows.append(dict(example=key, source=source, product=product, published_label=label,
                         view_a=files[0], view_b=files[1], original_a=views[0][0], original_b=views[1][0]))

    for product, target, a, b in STUDY:
        add("study", product, target, [(FIGURE, a), (FIGURE, b)])
    for source, product, target, first, a, second, b in AGENCY:
        add(source, product, target, [(f"{source}_{first}.jpg", a), (f"{source}_{second}.jpg", b)])
    with (OUTPUT / "examples.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Prepared {len(rows)} published comparisons at {OUTPUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Download missing public source files")
    prepare(parser.parse_args().download)
