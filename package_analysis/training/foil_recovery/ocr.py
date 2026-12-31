"""Cache independent, crop-aware OCR predictions for paired and unmodified number fields."""

import json

import cv2
import torch

from package_analysis.models.foil_digits import recover
from package_analysis.training.foil_recovery.data import WORK
from package_analysis.training.foil_recovery.fields import patches


def build():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    for split in ("train", "val", "external", "holdout"):
        samples = [
            (im, r["product"], len(r["expected"]))
            for r, _, im in patches(split)
            if r["kind"] == "dosage"
        ]
        values = recover(samples, device)
        (WORK / (split + "_ocr.json")).write_text(json.dumps(values))
        print(split, len(values), flush=True)


if __name__ == "__main__":
    build()
