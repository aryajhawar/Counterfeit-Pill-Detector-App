import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from package_analysis.ocr import extract_text
from package_analysis.image_processing import preprocess_image

import cv2


# Define image paths
original_path = (
    PROJECT_ROOT / "data" / "packaging" / "raw"
    / "images" / "test_image.jpg"
)

processed_path = (
    PROJECT_ROOT / "data" / "packaging" / "processed"
    / "preprocessed_test.jpg"
)


# Generate the preprocessed image
processed_image = preprocess_image(original_path)

cv2.imwrite(str(processed_path), processed_image)


# Run OCR on both images
original_results = extract_text(str(original_path))
processed_results = extract_text(str(processed_path))


def display_results(title, results):
    print(f"\n{'=' * 15} {title} {'=' * 15}")

    for item in results:
        print(
            f"Text: {item['text']} | "
            f"Confidence: {item['confidence']:.3f}"
        )

    if results:
        average = sum(
            item["confidence"] for item in results
        ) / len(results)

        print(f"\nAverage confidence: {average:.3f}")
    else:
        print("\nNo text detected.")


display_results("ORIGINAL IMAGE", original_results)
display_results("PREPROCESSED IMAGE", processed_results)
