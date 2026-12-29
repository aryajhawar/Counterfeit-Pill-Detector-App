"""Build the publication-only dataset, retaining the original label evidence."""
import argparse
import csv
import hashlib
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np

from pill_recognition.scripts import prepare_published_pills as published

ROOT = published.ROOT
ALERTS = ROOT / "data/annotations/dual_view_alerts.csv"
RAW = ROOT / "data/raw/dual_view_alerts"
DATA = ROOT / "data/processed/dual_view"
ROLES = {"study": "train", "cantest": "train", "dea": "agency", "fda": "agency",
         "victoria": "challenge", "queensland": "challenge"}


def alert_image(row, download):
    path = RAW / Path(row["url"]).name
    if path.exists():
        data = path.read_bytes()
    elif download:
        with urlopen(row["url"], timeout=30) as response:
            data = response.read(5_000_000)
    else:
        raise FileNotFoundError(f"Missing {path}. Run with --download")
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"Recheck alert and crop coordinates for {path.name}")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable image {path}")
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return image


def prepare(download=False):
    published.prepare(download)
    DATA.mkdir(parents=True, exist_ok=True)
    with (published.OUTPUT / "examples.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for k in ("view_a", "view_b"):
            row[k] = "../published_pills/" + row[k]

    with ALERTS.open() as stream:
        for alert in csv.DictReader(stream):
            image = alert_image(alert, download)
            row = {k: alert[k] for k in ("example", "source", "product", "published_label")}
            for side in ("a", "b"):
                box = tuple(map(int, alert["face_" + side].split()))
                name = f"{row['example']}_{side}.png"
                if not cv2.imwrite(str(DATA / name), published.face(image, box)):
                    raise OSError(name)
                row["view_" + side] = name
                row["original_" + side] = Path(alert["url"]).name
            rows.append(row)
    for row in rows:
        row["role"] = ROLES[row["source"]]
    with (DATA / "pairs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Prepared {len(rows)} published pairs in {DATA}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    prepare(parser.parse_args().download)
