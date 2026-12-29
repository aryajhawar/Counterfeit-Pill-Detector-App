"""Local packaging dataset tools. All inputs and outputs can be overridden."""
import csv
import random
import re
from datetime import datetime
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2

from .image_processing import save_image

DATA = Path(__file__).resolve().parent / "data"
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


def classify_filename(filename):
    """Recover capture time from camera and WhatsApp names when possible."""
    name = Path(filename).stem
    patterns = (
        (r"(\d{8}_\d{6})(?:_\d+|\(\d+\))?", "timestamp", "%Y%m%d_%H%M%S"),
        (r"IMG(\d{14})", "img_timestamp", "%Y%m%d%H%M%S"),
        (r"IMG_(\d{8}_\d{6})(?:_\d+| - Copy)?", "img_timestamp", "%Y%m%d_%H%M%S"),
        (r"IMG-(\d{8})-WA\d+(?:-[A-Za-z0-9]+)?", "whatsapp", "%Y%m%d"),
    )
    for pattern, category, fmt in patterns:
        match = re.fullmatch(pattern, name)
        if match:
            try:
                stamp = datetime.strptime(match[1], fmt)
            except ValueError:
                return "unknown", ""
            return category, stamp.date().isoformat() if category == "whatsapp" else stamp.isoformat(sep=" ")
    if re.fullmatch(r"IMG_\d+", name):
        return "numbered_camera", ""
    return "unknown", ""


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
            writer.writerow(["filename", "width", "height", "file_size_bytes", "readable",
                             "filename_type", "capture_datetime", "file_size_kb", "package_id",
                             "manufacturer", "flash_condition", "capture_device"])
            for path in paths:
                image = cv2.imread(str(path))
                ok = image is not None
                height, width = image.shape[:2] if ok else (None, None)
                size = path.stat().st_size
                writer.writerow([path.name, width, height, size, ok, *classify_filename(path.name),
                                 round(size / 1024, 2), "", "", "", ""])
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
