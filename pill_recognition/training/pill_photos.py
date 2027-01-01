"""Shared input checks for paired, tightly cropped photographs."""

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def prepare_pair(front, back, folder, seen):
    return prepare_photos((front, back), folder, seen)


def prepare_photos(inputs, folder, seen):
    if len(inputs) not in (1, 2):
        raise ValueError("Supply one or two photographs")
    paths = []
    for path in inputs:
        path = Path(path).resolve(strict=True)
        with Image.open(path, formats=("JPEG", "PNG", "WEBP")) as src:
            if (
                min(src.size) < 96
                or src.width * src.height > 32_000_000
                or getattr(src, "is_animated", False)
            ):
                raise ValueError("Use still photos at least 96 pixels per side and up to 32 MP")
            original = (
                src.size == (224, 224)
                and src.getexif().get(274, 1) == 1
                and src.mode == "RGB"
                and src.format in ("JPEG", "PNG")
            )
            image = ImageOps.exif_transpose(src).convert("RGB")
            # Include the outline of a smooth, unmarked side. Check before adding padding.
            center = image.convert("L").resize((128, 128))
            if np.asarray(center)[16:112, 16:112].std() < 2:
                raise ValueError("Insufficient detail at center. Use a focused crop of one pill")
            image = ImageOps.pad(image, (224, 224), color="black")
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        if digest in seen:
            raise ValueError("Duplicate photograph. Use distinct front and back images per sample")
        seen.add(digest)
        if not original:
            path = Path(folder) / (digest + ".png")
            image.save(path)
        paths.append(path)
    return tuple(paths)
