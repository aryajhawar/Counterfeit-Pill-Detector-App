import easyocr

# Initialize the OCR reader once when this module loads
reader = easyocr.Reader(['en'], gpu=False)


def extract_text(image_path):
    """
    Extract text from an image using EasyOCR.

    Args:
        image_path: Path to the image.

    Returns:
        A list of recognized text regions and confidence scores.
    """

    results = reader.readtext(image_path)

    extracted_data = []

    for detection in results:
        bounding_box, text, confidence = detection

        extracted_data.append({
            "text": text,
            "confidence": float(confidence),
            "bounding_box": bounding_box
        })

    return extracted_data
