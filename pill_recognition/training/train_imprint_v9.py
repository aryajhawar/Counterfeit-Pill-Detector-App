"""Fine-tune the V8 character CNN using partial, location-aware real annotations."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from pill_recognition.models.imprint_ocr_v8 import ALPHABET, CharacterDetector, normalize_imprint
from pill_recognition.training.train_imprint_v8 import Renderer, glyphs
from pill_recognition.training.train_pill_v7 import get_device
from pill_recognition.training.v7_features import DATA, ROOT, WEIGHTS
from pill_recognition.training.v8_features import OCR

ANNOTATIONS = ROOT / "data/annotations/train_imprints_v9.csv"
REAL_OCR = WEIGHTS / "imprint_ocr_v9.pth"


def load_annotations(path=ANNOTATIONS):
    allowed = {}
    for name in ("train", "train_reference"):
        with (DATA / f"{name}.csv").open() as f:
            allowed.update({r["resolved_path"]: r["pilltype_id"] for r in csv.DictReader(f)})
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if row["resolved_path"] not in allowed:
            raise ValueError("Imprint annotation outside the training split")
        if not row["text"] or not set(row["text"]) <= set(ALPHABET):
            raise ValueError("Invalid character in annotation")
    ids = sorted({allowed[r["resolved_path"]] for r in rows})
    held = set(ids[::7])
    groups = [[], []]
    for row in rows:
        groups[int(allowed[row["resolved_path"]] in held)].append(row)
    return groups


class RealWords:
    """Sample partial labels, ignoring all unannotated regions of an image."""
    y, x = np.mgrid[2:64:4, 2:64:4]

    def __init__(self, rows):
        self.rng = np.random.default_rng(97)
        self.samples = []
        for row in rows:
            image = cv2.imread(str(ROOT / row["resolved_path"]), cv2.IMREAD_GRAYSCALE)
            if image is None or image.shape != (224, 224):
                raise ValueError(f"Missing or malformed image {row['resolved_path']}")
            cx, cy, pitch, height = [float(row[k])*2.24 for k in
                                      ("center_x_pct", "center_y_pct", "spacing_pct", "height_pct")]
            self.samples.append((image, row["text"], cx-.5, cy-.5, pitch, height, int(row["ccw_turns"])))

    def render(self, index, augment):
        image, text, cx, cy, pitch, height, turns = self.samples[index]
        rng = self.rng
        scale = (rng.uniform(15, 23) if augment else 19.) / height
        angle = rng.uniform(-9, 9) if augment else 0.
        jitter = rng.uniform(-5, 5, 2) if augment else np.zeros(2)
        # Center a random character during training so long words see both ends.
        offsets = (np.arange(len(text)) - (len(text)-1)/2) * pitch * scale
        if augment and len(text) > 2:
            jitter[0] -= rng.choice(offsets) * .65
        matrix = cv2.getRotationMatrix2D((cx, cy), 90*turns + angle, scale)
        matrix[:, 2] += np.array([31.5-cx, 31.5-cy]) + jitter
        tile = cv2.warpAffine(image, matrix, (64, 64), borderMode=cv2.BORDER_REPLICATE)
        if augment:
            tile = cv2.GaussianBlur(tile.astype(np.float32), (0, 0), rng.uniform(.25, 1.1))
            tile += rng.normal(0, rng.uniform(0, 2), tile.shape).astype(np.float32)
        labels = np.full((16, 16), -100, dtype=np.int64)
        theta = np.deg2rad(angle)
        for letter, offset in zip(text, offsets):
            x = 32 + jitter[0] + offset*np.cos(theta)
            y = 32 + jitter[1] - offset*np.sin(theta)
            if 3 < x < 61:
                distance = (self.x - x)**2 + (self.y - y)**2
                labels[distance <= 3.3**2] = ALPHABET.index(letter) + 1
        return normalize_imprint(tile), labels

    def batch(self, indices, device, augment=True):
        x, y = zip(*(self.render(i, augment) for i in indices))
        return torch.from_numpy(np.stack(x)[:, None]).to(device), torch.from_numpy(np.stack(y)).to(device)


@torch.no_grad()
def check(model, x, y):
    model.eval()
    # Accuracy at annotated grid cells, not a transcription or retrieval metric.
    out = model(x)
    acc = ((out.argmax(1) == y) & (y > 0)).sum() / (y > 0).sum()
    return acc.item(), -F.cross_entropy(out, y).item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=26)
    parser.add_argument("--output", type=Path, default=REAL_OCR)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    torch.manual_seed(97)
    device = get_device()
    train, held = load_annotations()
    print(f"Real text regions: {len(train)} training, {len(held)} held out.")
    words = RealWords(train)
    xval, yval = RealWords(held).batch(range(len(held)), device, augment=False)
    synth = Renderer(glyphs(), 97)
    ck = torch.load(OCR, map_location="cpu", weights_only=True)
    model = CharacterDetector()
    model.load_state_dict(ck["model"])
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00045)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    weights = torch.ones(37, device=device)
    weights[0] = .07
    print("Before fine-tuning:", check(model, xval, yval))
    best = None
    args.output.parent.mkdir(exist_ok=True, parents=True)
    for epoch in range(args.epochs):
        model.train()
        for ids in np.array_split(words.rng.permutation(len(train)), 12):
            x, y = words.batch(ids, device)
            # Preserve the background class and rare letters with synthetic replay.
            sx, sy = synth.batch(14, device)
            logits = model(torch.cat((x, sx)))
            loss = F.cross_entropy(logits[:len(x)], y)
            loss += .65 * F.cross_entropy(logits[len(x):], sy, weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()
        score = check(model, xval, yval)
        print(f"Epoch {epoch+1}, held-out labeled-cell accuracy {score[0]:.3f}")
        if best is None or score > best:
            best = score
            torch.save({"model": model.state_dict(), "alphabet": ALPHABET, "epoch": epoch+1,
                        "cell_accuracy": score[0]}, args.output)


if __name__ == "__main__":
    main()
