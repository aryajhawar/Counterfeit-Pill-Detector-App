import sys
from pathlib import Path

# Locate the project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Add the project root to Python's import path
sys.path.insert(0, str(PROJECT_ROOT))

from package_analysis.ocr import extract_text

image_path = PROJECT_ROOT / "data" / "packaging" / "raw" / "images" / "test_image.jpg"

results = extract_text(str(image_path))

print("\nOCR RESULTS\n")

for item in results:
    print("Text:", item["text"])
    print("Confidence:", round(item["confidence"], 3))
    print("----------------------")
