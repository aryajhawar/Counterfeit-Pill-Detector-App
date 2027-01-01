"""Rebuild the mixed-view publication inventory from pinned local sources."""

import argparse
import csv
from hashlib import sha256
from itertools import combinations
from urllib.request import urlopen

import cv2
import numpy as np

from pill_recognition.scripts.prepare_dual_view import DATA, ROOT
from pill_recognition.scripts.prepare_published_pills import face

RAW = ROOT / "data/raw/pill_audit"
FACES = ROOT / "data/annotations/pill_faces.csv"
CROPS = ROOT / "data/processed/mixed_view"
REPORT = ROOT / "evaluation/screening/mixed_view"
INVENTORY = REPORT / "inventory.csv"


def read_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write_rows(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def ensure(row, download):
    dest = RAW / row["file"]
    if dest.exists():
        data = dest.read_bytes()
    elif download:
        with urlopen(row["url"], timeout=60) as resp:
            data = resp.read()
    else:
        raise FileNotFoundError(f"{dest} missing. Run prepare_mixed_view with --download.")
    if sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"Changed source: {dest.name}")
    if not dest.exists():
        dest.write_bytes(data)
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def legacy():
    for r in read_rows(DATA / "pairs.csv"):
        source = r["source"]
        role = {"study": "development", "dea": "agency", "fda": "agency"}.get(source, "alerts")
        yield dict(
            example=r["example"],
            source=source,
            product=r["product"],
            published_label=r["published_label"],
            evidence="presumed"
            if r["published_label"] == "presumed_authentic"
            else "published-" + source,
            role=role,
            original_a=r["original_a"],
            original_b=r["original_b"],
            view_a=(DATA / r["view_a"]).resolve().relative_to(ROOT).as_posix(),
            view_b=(DATA / r["view_b"]).resolve().relative_to(ROOT).as_posix(),
        )


def singles(download):
    for r in read_rows(FACES):
        photo = ensure(r, download)
        tile = face(photo, [int(r[k]) for k in ("x", "y", "rx", "ry", "degrees")])
        path = CROPS / (r["example"] + ".png")
        if not cv2.imwrite(str(path), tile):
            raise OSError(path)
        yield {
            k: r[k] for k in ("example", "source", "product", "published_label", "evidence", "role")
        } | dict(
            original_a=r["file"], original_b="", view_a=path.relative_to(ROOT).as_posix(), view_b=""
        )


def late_pairs(download):
    """One example per photographed type, not two replicates per photograph."""
    figure = ensure(
        dict(
            file="novidar.jpg",
            url="https://pmc-oa-opendata.s3.amazonaws.com/PMC4831186.1/12936_2016_1259_Fig1_HTML.jpg",
            sha256="157ff4094b95f2b63091fb014b85524851b5c7d31111d694001830f099521712",
        ),
        download,
    )
    for kind, front, back in [
        ("N", (74, 257), (239, 257)),
        ("X", (408, 340), (572, 338)),
        ("Y", (408, 263), (569, 259)),
    ]:
        views = {}
        for side, center in zip(("a", "b"), (front, back)):
            path = CROPS / f"novidar_{kind}_{side}.png"
            if not cv2.imwrite(str(path), face(figure, (*center, 23, 23))):
                raise OSError(path)
            views["view_" + side] = path.relative_to(ROOT).as_posix()
        yield dict(
            example="novidar_" + kind,
            source="khuluza",
            product="novidar",
            published_label="presumed_authentic" if kind == "N" else "counterfeit",
            evidence="TLC-consistent" if kind == "N" else "wrong-active-ingredient",
            role="late_check",
            original_a="novidar.jpg",
            original_b="novidar.jpg",
            **views,
        )


def visual_hash(img):
    # Perceptual hash used for review only. Similar imprints can collide.
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    grid = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(grid)[:8, :8].ravel()[1:]
    return low > np.median(low)


def audit(rows):
    ids = set()
    owners = {}
    seen = {}
    fingerprints = {}
    for r in rows:
        if r["example"] in ids:
            raise ValueError("Repeated example")
        ids.add(r["example"])
        group = (r["source"], r["role"])
        for side in ("a", "b"):
            r["pixels_" + side] = ""
            if not r["view_" + side]:
                continue
            origin = r["original_" + side]
            if r["role"] != "exclude" and owners.setdefault(origin, group) != group:
                raise ValueError(f"Shared original across groups: {origin}")
            img = cv2.imread(str(ROOT / r["view_" + side]))
            if img is None or img.shape != (224, 224, 3):
                raise ValueError(f"Invalid crop: {r['example']}")
            digest = sha256(img.tobytes()).hexdigest()
            if digest in seen:
                raise ValueError(f"Duplicate pixels: {seen[digest]} and {r['example']}")
            seen[digest] = r["example"]
            r["pixels_" + side] = digest
            fingerprints[(r["example"] + "_" + side, r["source"])] = visual_hash(img)
    candidates = []
    for a, b in combinations(fingerprints, 2):
        distance = int(np.count_nonzero(fingerprints[a] != fingerprints[b]))
        if distance <= 5:
            candidates.append(
                dict(first=a[0], second=b[0], distance=distance, cross_source=a[1] != b[1])
            )
    return candidates


def prepare(download=False):
    RAW.mkdir(exist_ok=True, parents=True)
    CROPS.mkdir(exist_ok=True, parents=True)
    rows = [*legacy(), *singles(download)]
    combined = rows + list(late_pairs(download))
    candidates = audit(combined)
    write_rows(REPORT / "combined.csv", combined)
    write_rows(REPORT / "similar.csv", candidates, ["first", "second", "distance", "cross_source"])
    write_rows(INVENTORY, rows)
    print(f"{len(combined)} examples, {len(candidates)} similar pairs for review")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--download", action="store_true")
    prepare(cli.parse_args().download)
