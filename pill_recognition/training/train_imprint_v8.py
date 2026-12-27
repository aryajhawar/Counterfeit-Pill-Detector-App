"""Train character localization and recognition without pill IDs or test images."""
import argparse
import math
from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.nn import functional as F

from pill_recognition.models.imprint_ocr_v8 import ALPHABET, STRIDE, CharacterDetector, normalize_imprint
from pill_recognition.training.train_pill_v7 import get_device
from pill_recognition.training.v7_features import WEIGHTS

OCR = WEIGHTS / "imprint_ocr_v8.pth"
SIZE = 64


def glyphs():
    # Use installed fonts only. Pillow's default font is a portable fallback.
    folder = Path("/System/Library/Fonts/Supplemental")
    names = ("Arial", "Arial Bold", "Arial Narrow", "Arial Narrow Bold", "Verdana",
             "Arial Rounded Bold", "Tahoma", "Trebuchet MS", "DIN Alternate Bold",
             "Times New Roman", "Courier New", "GillSans", "Georgia")
    fonts = [ImageFont.truetype(str(folder / (name + ext)), 54)
             for name in names for ext in (".ttf", ".ttc") if (folder / (name + ext)).exists()]
    for name in ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Regular.ttf"):
        try:
            fonts.append(ImageFont.truetype(name, 54))
        except OSError:
            pass
    if not fonts:
        fonts = [ImageFont.load_default(size=54)]
    bank = []
    for font in fonts:
        row = []
        for c in ALPHABET:
            canvas = Image.new("L", (96, 96))
            ImageDraw.Draw(canvas).text((48, 48), c, fill=255, font=font, anchor="mm")
            row.append(np.asarray(canvas.crop(canvas.getbbox()), dtype=np.float32) / 255)
        bank.append(row)
    return bank


class Renderer:
    grid = np.arange(STRIDE // 2, SIZE, STRIDE)
    xx, yy = np.meshgrid(grid, grid)

    def __init__(self, bank, seed, borders=True):
        self.borders = borders
        self.bank = bank
        self.rng = random.Random(seed)
        self.noise = np.random.default_rng(seed)

    def scene(self):
        r = self.rng
        field = np.zeros((SIZE, SIZE), np.float32)
        h = r.randint(15, 24)
        stretch = r.uniform(.76, 1.11)
        font = r.choice(self.bank)
        centers = []
        for top in ([r.randint(8, 34)] if r.random() < .4 else [r.randint(1, 9), r.randint(32, 40)]):
            x = r.randint(-9, 12)
            while x < SIZE - 7:
                index = r.randrange(10 if r.random() < .45 else len(ALPHABET))
                glyph = font[index]
                w = max(5, min(26, round(h * stretch * glyph.shape[1] / glyph.shape[0])))
                y = max(0, min(SIZE - h, top + r.randint(-1, 1)))
                tile = cv2.resize(glyph, (w, h), interpolation=cv2.INTER_AREA)
                start, end = max(0, x), min(x+w, SIZE)
                if end > start:
                    field[y:y+h, start:end] = tile[:, start-x:end-x]
                    centers.append((x + w/2, y + h/2, index + 1))
                x += w + r.randint(1, 6)
        if r.random() < (.20 if self.borders else .14):
            field.fill(0)
            centers.clear()
        if r.random() < (.47 if self.borders else .4):
            pos = r.randint(0, SIZE)
            cv2.line(field, (pos, 0), (pos+r.randint(-4, 4), SIZE), 1., r.randint(1, 4))
        if r.random() < (.33 if self.borders else .25):
            cv2.circle(field, (32, 32), r.randint(24, 42), 1., r.randint(1, 5))
        matrix = cv2.getRotationMatrix2D((32, 32), r.uniform(-10, 10), 1.)
        field = cv2.warpAffine(field, matrix, (SIZE, SIZE))
        sigma = r.uniform(.45, 1.55)
        mask = cv2.GaussianBlur(field, (0, 0), sigma)
        if r.random() < .68:
            # Directional derivative of a relief surface under oblique light.
            theta = r.random() * 2 * math.pi
            dx = cv2.Sobel(mask, -1, 1, 0)
            dy = cv2.Sobel(mask, -1, 0, 1)
            detail = (math.cos(theta)*dx + math.sin(theta)*dy) * sigma / 3
            detail += r.uniform(-.55, .2) * mask
        else:
            detail = mask * (1 if r.random() < .1 else -1)
        contrast = r.uniform(6, 65)
        image = detail * contrast + r.uniform(72, 184)
        # Simulate a lit rim, a cast shadow, the boundary of a two-color
        # capsule or black padding. Occluded character centers are ignored.
        occlusion = np.zeros_like(image)
        if self.borders and r.random() < .85:
            if r.random() < .55:
                center = (r.randint(20, 44), r.randint(18, 46))
                axes = (r.randint(25, 58), r.randint(19, 48))
                cv2.ellipse(occlusion, center, axes, r.uniform(-15, 15), 0, 360, 1., -1)
                occlusion = 1. - occlusion
            else:
                occlusion[:r.randint(3, 30)] = 1
                occlusion = np.ascontiguousarray(np.rot90(occlusion, r.randrange(4)))
            shade = cv2.GaussianBlur(occlusion, (0, 0), r.uniform(.7, 3.))
            image += (shade - occlusion) * r.uniform(-95, 95)
            image = image * (1. - occlusion) + occlusion * r.uniform(0, 180)
        noise = self.noise.standard_normal(field.shape, dtype=np.float32)
        image += r.uniform(0, .20) * contrast * cv2.GaussianBlur(noise, (0, 0), .9)
        image = cv2.GaussianBlur(image, (0, 0), r.uniform(.25, 1.3))
        image += noise * r.uniform(.5, 5)
        image = np.clip(image, 0, 255).astype(np.uint8)
        if r.random() < .6:
            jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, r.randint(58, 96)])[1]
            image = cv2.imdecode(jpg, cv2.IMREAD_GRAYSCALE)

        labels = np.zeros(self.xx.shape, np.int64)
        for cx, cy, label in centers:
            x, y = matrix @ (cx, cy, 1)
            if 0 <= x < SIZE and 0 <= y < SIZE and occlusion[int(y), int(x)] > .5:
                continue
            dist = (self.xx - x)**2 + (self.yy - y)**2
            labels[(dist < 6**2) & (labels == 0)] = -100
            if 4 < x < SIZE-4 and 6 < y < SIZE-6:
                labels[dist <= 3.6**2] = label
        return normalize_imprint(image), labels

    def batch(self, size, device):
        x, y = zip(*(self.scene() for _ in range(size)))
        return (torch.from_numpy(np.stack(x)[:, None]).to(device),
                torch.from_numpy(np.stack(y)).to(device))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2200)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--init", type=Path, help="Continue training from a character checkpoint")
    parser.add_argument("--output", type=Path, default=OCR)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    torch.manual_seed(82)
    device = get_device()
    bank = glyphs()
    print(f"Training on {device} with {len(bank)} fonts")
    renderer = Renderer(bank, 83 if args.init else 82, borders=bool(args.init))
    checks, targets = Renderer(bank, 952).batch(256, device)
    model = CharacterDetector().to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=True)["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, .0015 if args.init else .003, args.steps, pct_start=.1)
    weights = torch.ones(len(ALPHABET) + 1, device=device)
    weights[0] = .07
    args.output.parent.mkdir(exist_ok=True, parents=True)
    for step in range(1, args.steps + 1):
        x, y = renderer.batch(args.batch_size, device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x), y, weight=weights)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % 200 == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                predicted = model(checks).argmax(1)
                acc = ((predicted == targets) & (targets > 0)).sum() / (targets > 0).sum()
                print(f"Step {step} loss {loss.item():.3f}, synthetic positive-cell accuracy {acc.item():.3f}")
                torch.save({"model": model.state_dict(), "alphabet": ALPHABET, "steps": step},
                           args.output)


if __name__ == "__main__":
    main()
