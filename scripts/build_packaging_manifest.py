import csv
import re
from pathlib import Path
from datetime import datetime

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = (
    PROJECT_ROOT
    / "data"
    / "packaging"
    / "raw"
    / "images"
    / "mobile_captured_drug_packs"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "packaging"
    / "processed"
    / "image_manifest.csv"
)


def classify_filename(filename):
    """Identify filename format and extract date/time when possible."""

    name = Path(filename).stem

    # Standard timestamp: 20210831_123238
    match = re.fullmatch(
        r"(\d{8}_\d{6})(?:_\d+|\(\d+\))?",
        name
    )

    if match:
        timestamp = datetime.strptime(
            match.group(1), "%Y%m%d_%H%M%S"
        )
        return "timestamp", timestamp.isoformat(sep=" ")

    # IMG timestamp: IMG20210831184819
    match = re.fullmatch(r"IMG(\d{14})", name)

    if match:
        timestamp = datetime.strptime(
            match.group(1), "%Y%m%d%H%M%S"
        )
        return "img_timestamp", timestamp.isoformat(sep=" ")

    # IMG timestamp with underscore: IMG_20210831_130059
    match = re.fullmatch(
        r"IMG_(\d{8}_\d{6})(?:_\d+| - Copy)?",
        name
    )

    if match:
        timestamp = datetime.strptime(
            match.group(1), "%Y%m%d_%H%M%S"
        )
        return "img_timestamp", timestamp.isoformat(sep=" ")

    # WhatsApp filename
    match = re.fullmatch(
        r"IMG-(\d{8})-WA(\d+)(?:-[A-Za-z0-9]+)?",
        name
    )

    if match:
        date = datetime.strptime(
            match.group(1), "%Y%m%d"
        ).date()

        return "whatsapp", date.isoformat()

    # Numbered camera filename
    if re.fullmatch(r"IMG_\d+", name):
        return "numbered_camera", ""

    return "unknown", ""


def inspect_image(image_path):
    """Collect basic image properties."""

    file_size_kb = round(
        image_path.stat().st_size / 1024, 2
    )

    image = cv2.imread(str(image_path))

    if image is None:
        return {
            "width": "",
            "height": "",
            "readable": False,
            "file_size_kb": file_size_kb
        }

    height, width = image.shape[:2]

    return {
        "width": width,
        "height": height,
        "readable": True,
        "file_size_kb": file_size_kb
    }


def main():
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        path for path in IMAGE_DIR.iterdir()
        if path.is_file() and path.suffix.lower() == ".jpg"
    )

    fieldnames = [
        "filename",
        "filename_type",
        "capture_datetime",
        "width",
        "height",
        "file_size_kb",
        "readable",
        "package_id",
        "manufacturer",
        "flash_condition",
        "capture_device"
    ]

    total_readable = 0
    total_unreadable = 0

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for index, image_path in enumerate(image_paths, start=1):

            filename_type, capture_datetime = (
                classify_filename(image_path.name)
            )

            image_info = inspect_image(image_path)

            if image_info["readable"]:
                total_readable += 1
            else:
                total_unreadable += 1

            writer.writerow({
                "filename": image_path.name,
                "filename_type": filename_type,
                "capture_datetime": capture_datetime,
                "width": image_info["width"],
                "height": image_info["height"],
                "file_size_kb": image_info["file_size_kb"],
                "readable": image_info["readable"],
                "package_id": "",
                "manufacturer": "",
                "flash_condition": "",
                "capture_device": ""
            })

            if index % 100 == 0:
                print(f"Processed {index}/{len(image_paths)} images")

    print("\nMANIFEST COMPLETE")
    print("Total images:", len(image_paths))
    print("Readable images:", total_readable)
    print("Unreadable images:", total_unreadable)
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
