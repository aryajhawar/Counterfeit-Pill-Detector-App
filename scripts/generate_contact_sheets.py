import csv
import math
from pathlib import Path

import cv2
import numpy as np


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = (
    PROJECT_ROOT
    / "data"
    / "packaging"
    / "raw"
    / "images"
    / "mobile_captured_drug_packs"
)

MANIFEST_FILE = (
    PROJECT_ROOT
    / "data"
    / "packaging"
    / "processed"
    / "image_manifest.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "packaging"
    / "processed"
    / "contact_sheets"
)


# --------------------------------------------------
# CONTACT SHEET SETTINGS
# --------------------------------------------------

IMAGES_PER_SHEET = 40

COLUMNS = 5
ROWS = 8

THUMBNAIL_WIDTH = 240
THUMBNAIL_HEIGHT = 240

LABEL_HEIGHT = 35
CELL_PADDING = 10

BACKGROUND_COLOR = (245, 245, 245)
TEXT_COLOR = (30, 30, 30)


# --------------------------------------------------
# LOAD IMAGE MANIFEST
# --------------------------------------------------

def load_manifest():
    """Read image filenames from the existing manifest."""

    if not MANIFEST_FILE.exists():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_FILE}"
        )

    with open(
        MANIFEST_FILE,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        filenames = [
            row["filename"]
            for row in reader
            if row.get("filename")
        ]

    return filenames


# --------------------------------------------------
# CREATE IMAGE THUMBNAIL
# --------------------------------------------------

def create_thumbnail(image_path):
    """Resize an image while preserving its aspect ratio."""

    image = cv2.imread(str(image_path))

    if image is None:
        return None

    height, width = image.shape[:2]

    scale = min(
        THUMBNAIL_WIDTH / width,
        THUMBNAIL_HEIGHT / height
    )

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    thumbnail = np.full(
        (THUMBNAIL_HEIGHT, THUMBNAIL_WIDTH, 3),
        255,
        dtype=np.uint8
    )

    x_offset = (THUMBNAIL_WIDTH - new_width) // 2
    y_offset = (THUMBNAIL_HEIGHT - new_height) // 2

    thumbnail[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized

    return thumbnail


# --------------------------------------------------
# CREATE A CONTACT SHEET
# --------------------------------------------------

def create_contact_sheet(filenames, sheet_number):
    """Arrange a group of image thumbnails into a grid."""

    cell_width = THUMBNAIL_WIDTH + CELL_PADDING * 2

    cell_height = (
        THUMBNAIL_HEIGHT
        + LABEL_HEIGHT
        + CELL_PADDING * 2
    )

    sheet_width = COLUMNS * cell_width
    sheet_height = ROWS * cell_height

    sheet = np.full(
        (sheet_height, sheet_width, 3),
        BACKGROUND_COLOR,
        dtype=np.uint8
    )

    for index, filename in enumerate(filenames):

        image_path = IMAGE_DIR / filename

        thumbnail = create_thumbnail(image_path)

        if thumbnail is None:
            print("Could not load:", filename)
            continue

        row = index // COLUMNS
        column = index % COLUMNS

        x = column * cell_width + CELL_PADDING
        y = row * cell_height + CELL_PADDING

        sheet[
            y:y + THUMBNAIL_HEIGHT,
            x:x + THUMBNAIL_WIDTH
        ] = thumbnail

        label = filename

        font = cv2.FONT_HERSHEY_SIMPLEX

        font_scale = 0.35
        thickness = 1

        # Shorten labels that are too long
        max_characters = 25

        if len(label) > max_characters:
            label = label[:max_characters - 3] + "..."

        text_size = cv2.getTextSize(
            label,
            font,
            font_scale,
            thickness
        )[0]

        text_x = x + max(
            0,
            (THUMBNAIL_WIDTH - text_size[0]) // 2
        )

        text_y = y + THUMBNAIL_HEIGHT + 20

        cv2.putText(
            sheet,
            label,
            (text_x, text_y),
            font,
            font_scale,
            TEXT_COLOR,
            thickness,
            cv2.LINE_AA
        )

    output_path = (
        OUTPUT_DIR
        / f"contact_sheet_{sheet_number:02d}.jpg"
    )

    cv2.imwrite(
        str(output_path),
        sheet,
        [cv2.IMWRITE_JPEG_QUALITY, 90]
    )

    print("Saved:", output_path.name)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    filenames = load_manifest()

    total_images = len(filenames)

    if total_images == 0:
        print("No images found in manifest.")
        return

    total_sheets = math.ceil(
        total_images / IMAGES_PER_SHEET
    )

    print("\nGENERATING CONTACT SHEETS")
    print("Total images:", total_images)
    print("Images per sheet:", IMAGES_PER_SHEET)
    print("Total sheets:", total_sheets)

    for sheet_index in range(total_sheets):

        start = sheet_index * IMAGES_PER_SHEET
        end = start + IMAGES_PER_SHEET

        batch = filenames[start:end]

        create_contact_sheet(
            batch,
            sheet_index + 1
        )

    print("\nCONTACT SHEETS COMPLETE")
    print("Saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
