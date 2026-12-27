"""Local packaging dataset tools. All inputs and outputs can be overridden."""
import csv
import random
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2

from .image_processing import save_image

DATA = Path(__file__).resolve().parents[1] / "data/packaging"
RAW = DATA / "raw/images"
IMAGES = RAW / "mobile_captured_drug_packs"
PROCESSED = DATA / "processed"
SAMPLE = RAW / "test_image.jpg"
ENHANCED = PROCESSED / "preprocessed_test.jpg"


def jpeg_files(directory):
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing packaging image directory: {directory}")
    files = sorted(p for p in directory.iterdir()
                   if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"})
    if not files:
        raise ValueError(f"No JPEG files found in {directory}")
    return files


def build_manifest(directory=IMAGES, output=PROCESSED / "image_manifest.csv"):
    paths = jpeg_files(directory)
    output = Path(output)
    if output.suffix.lower() != ".csv":
        raise ValueError("Manifest output must be a CSV file")
    output.parent.mkdir(parents=True, exist_ok=True)
    readable = 0
    # Never truncate the previous manifest on a missing dataset or failed scan.
    stream = NamedTemporaryFile("w", dir=output.parent, newline="", encoding="utf-8",
                                delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            writer = csv.writer(stream)
            writer.writerow(["filename", "width", "height", "file_size_bytes", "readable"])
            for path in paths:
                image = cv2.imread(str(path))
                ok = image is not None
                height, width = image.shape[:2] if ok else (None, None)
                writer.writerow([path.name, width, height, path.stat().st_size, ok])
                readable += int(ok)
        if not readable:
            raise ValueError(f"No readable images in {directory}")
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Saved {output} ({readable} readable, {len(paths) - readable} unreadable)")


def sample_images(directory=IMAGES, output=PROCESSED / "sample_images", limit=12):
    if limit < 1:
        raise ValueError("Sample limit must be positive")
    paths = jpeg_files(directory)
    output = Path(output)
    if output.resolve() == Path(directory).resolve():
        raise ValueError("Choose a separate directory for samples")
    random.Random(42).shuffle(paths)
    saved = []
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            print(f"Skipping unreadable image: {path}", file=sys.stderr)
            continue
        dest = output / f"sample_{len(saved) + 1}.jpg"
        save_image(dest, image)
        saved.append(dest)
        print(f"{path.name} -> {dest}")
        if len(saved) == limit:
            break
    if not saved:
        raise ValueError(f"No readable images in {directory}")
    return saved
