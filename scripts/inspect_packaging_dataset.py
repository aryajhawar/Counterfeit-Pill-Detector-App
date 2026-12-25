import random
from pathlib import Path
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

SAMPLE_DIR = (
    PROJECT_ROOT
    / "data"
    / "packaging"
    / "processed"
    / "sample_images"
)

SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

image_paths = sorted(IMAGE_DIR.glob("*.jpg"))

random.seed(42)
sample_paths = random.sample(image_paths, min(12, len(image_paths)))

for index, image_path in enumerate(sample_paths, start=1):
    image = cv2.imread(str(image_path))

    output_path = SAMPLE_DIR / f"sample_{index}.jpg"

    cv2.imwrite(str(output_path), image)

    print(f"{index}. {image_path.name} -> {output_path.name}")

print("\nSample images saved to:", SAMPLE_DIR)