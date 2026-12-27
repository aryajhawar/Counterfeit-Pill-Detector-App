"""English packaging OCR. Only initialize EasyOCR on first use."""
from functools import lru_cache


@lru_cache(maxsize=1)
def get_reader():
    try:
        import easyocr
    except ModuleNotFoundError as exc:
        if exc.name != "easyocr":
            raise
        raise RuntimeError(
            "EasyOCR is required for packaging OCR. Run python -m pip install -r requirements.txt"
        ) from exc
    return easyocr.Reader(["en"], gpu=False, verbose=False)


def extract_text(image_path):
    """Return text, confidence and bounding box for each detected region."""
    return [
        {"text": text, "confidence": float(confidence), "bounding_box": box}
        for box, text, confidence in get_reader().readtext(str(image_path))
    ]
