import csv
from pathlib import Path
import cv2

# Find the project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset location
IMAGE_DIR = (
    PROJECT_ROOT
    / "data"
    / "packaging"
    / "raw"
    / "images"
    / "mobile_captured_drug_packs"
)

# Output CSV location
OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "packaging"
    / "processed"
    / "image_manifest.csv"
)


def build_manifest():
    image_paths = sorted(IMAGE_DIR.glob("*.jpg"))

    rows = []

    for index, image_path in enumerate(image_paths, start=1):

        # Read image dimensions
        image = cv2.imread(str(image_path))

        if image is not None:
            height, width = image.shape[:2]
            readable = True
        else:
            height = None
            width = None
            readable = False

        rows.append({
            "filename": image_path.name,
            "width": width,
            "height": height,
            "file_size_bytes": image_path.stat().st_size,
            "readable": readable
        })

        if index % 100 == 0:
            print(f"Processed {index}/{len(image_paths)} images")

    # Save the manifest
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "filename",
                "width",
                "height",
                "file_size_bytes",
                "readable"
            ]
        )

        writer.writeheader()
        writer.writerows(rows)

    readable_count = sum(row["readable"] for row in rows)

    print("\nMANIFEST COMPLETE")
    print("Total images:", len(rows))
    print("Readable images:", readable_count)
    print("Unreadable images:", len(rows) - readable_count)
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    build_manifest()
