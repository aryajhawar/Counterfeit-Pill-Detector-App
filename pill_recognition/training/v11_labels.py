"""Use only explicitly confirmed training imprints for V11 adaptation."""
import csv
import math

import torch
from torch.nn import functional as F

from pill_recognition.models.imprint_ocr_v8 import CharacterDetector, ALPHABET
from pill_recognition.training.train_imprint_v9 import REAL_OCR, RealWords
from pill_recognition.training.v7_features import DATA, ROOT

REVIEW = ROOT / "data/annotations/v11_review.csv"


def verified(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    allowed = set()
    for source in ("train", "train_reference"):
        with (DATA / (source + ".csv")).open() as stream:
            allowed.update(r["resolved_path"] for r in csv.DictReader(stream))
    kept = []
    for row in rows:
        status = row["verified"].strip().lower()
        if status in ("pending", "", "no", "rejected"):
            continue
        if status != "yes" or not row["reviewer"].strip():
            raise ValueError("Each confirmed label needs verified=yes and reviewer attribution")
        if row["resolved_path"] not in allowed:
            raise ValueError("Imprint outside the training set")
        if not row["text"] or not set(row["text"]) <= set(ALPHABET):
            raise ValueError("Invalid imprint")
        for name in ("center_x_pct", "center_y_pct", "spacing_pct", "height_pct"):
            if not 0 < float(row[name]) <= 100:
                raise ValueError("Invalid annotation geometry")
        if int(row["ccw_turns"]) not in range(4):
            raise ValueError("Invalid orientation")
        kept.append(row)
    return kept


def reader(rows):
    """Adapt the last convolutional block and classifier, retaining earlier filters."""
    model = CharacterDetector()
    model.load_state_dict(torch.load(REAL_OCR, map_location="cpu", weights_only=True)["model"])
    model.eval().requires_grad_(False)
    if not rows:
        return model
    words = RealWords(rows)
    model.net[-2:].requires_grad_(True)
    opt = torch.optim.AdamW(model.net[-2:].parameters(), lr=.00012)
    # Keep batch statistics frozen on small review batches.
    for _ in range(10):
        for indices in torch.randperm(len(rows)).split(16):
            x, y = words.batch(indices.tolist(), "cpu")
            loss = F.cross_entropy(model(x), y)
            if not math.isfinite(loss.item()):
                raise ValueError("Non-finite character loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model.requires_grad_(False)
