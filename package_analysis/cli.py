"""Entry points for the packaging utilities."""
from argparse import ArgumentParser
from pathlib import Path

from .dataset import ENHANCED, IMAGES, PROCESSED, SAMPLE, build_manifest, sample_images
from .image_processing import preprocess_to_file
from .ocr import extract_text


def manifest():
    parser = ArgumentParser(description="Index packaging JPEG files")
    parser.add_argument("--image-dir", type=Path, default=IMAGES)
    parser.add_argument("--output", type=Path, default=PROCESSED / "image_manifest.csv")
    args = parser.parse_args()
    build_manifest(args.image_dir, args.output)


def inspect_images():
    parser = ArgumentParser(description="Sample readable packaging images")
    parser.add_argument("--image-dir", type=Path, default=IMAGES)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED / "sample_images")
    parser.add_argument("--limit", type=int, default=12)
    args = parser.parse_args()
    sample_images(args.image_dir, args.output_dir, args.limit)


def image_args(description, save=True):
    parser = ArgumentParser(description=description)
    parser.add_argument("--image", type=Path, default=SAMPLE)
    if save:
        parser.add_argument("--output", type=Path, default=ENHANCED)
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"Missing packaging image: {args.image}")
    return args


def preprocess():
    args = image_args("Enhance a packaging photograph")
    preprocess_to_file(args.image, args.output)
    print(f"Saved image to {args.output}")


def display(path):
    results = extract_text(path)
    print(path)
    for item in results:
        print(f"{item['text']} | Confidence: {item['confidence']:.3f}")
    if results:
        average = sum(item["confidence"] for item in results) / len(results)
        print(f"Average confidence: {average:.3f}")
    else:
        print("No text detected.")


def read_text():
    display(image_args("Read packaging text", save=False).image)


def compare():
    args = image_args("Compare OCR before and after contrast enhancement")
    preprocess_to_file(args.image, args.output)
    display(args.image)
    display(args.output)
