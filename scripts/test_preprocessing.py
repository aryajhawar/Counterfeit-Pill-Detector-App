import sys
from pathlib import Path
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from package_analysis.image_processing import preprocess_image

image_path = (
    PROJECT_ROOT
    / "data"
    / "packaging"
    / "raw"
    / "images"
    / "test_image.jpg"
)

processed = preprocess_image(image_path)

output_path = (
    PROJECT_ROOT
    / "data"
    / "packaging"
    / "processed"
    / "preprocessed_test.jpg"
)

cv2.imwrite(str(output_path), processed)

print("Preprocessing successful!")
print("Saved image to:", output_path)
