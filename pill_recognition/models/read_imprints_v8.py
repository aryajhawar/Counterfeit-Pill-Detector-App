"""Read alphanumeric imprints at several character sizes and orientations."""
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from pill_recognition.models.imprint_ocr_v8 import ALPHABET, STRIDE, CharacterDetector, normalize_imprint

SIZES = (64, 96, 136, 184, 240)
GRID = 24


def read_crop(path):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Cannot read image {path}")
    rows, cols = [np.flatnonzero(gray.mean(axis) > 3) for axis in (1, 0)]
    if not rows.size or not cols.size:
        raise ValueError(f"Blank image {path}")
    # Align the long axis and extend edge pixels over black padding.
    y, x = rows[[0,-1]], cols[[0,-1]]
    crop = gray[y[0]:y[1]+1, x[0]:x[1]+1]
    h, w = crop.shape
    if h > w:
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
        h, w = w, h
    pad = (w-h)//2
    return cv2.copyMakeBorder(crop, pad, w-h-pad, 0, 0, cv2.BORDER_REPLICATE), h/w


def center_mask(ratios):
    y, x = np.mgrid[:GRID, :GRID] + .5 - GRID/2
    dx = abs(x) / (GRID * .45)
    dy = abs(y) / (GRID * .42 * np.asarray(ratios)[:, None, None])
    # Long capsules have straight sides and round tablets have a curved edge.
    distance = np.maximum(np.maximum(dx, dy), np.sqrt(dx**2 + dy**2) * .83)
    return np.clip((1.08 - distance) * 6, 0, 1).astype(np.float32)


@torch.inference_mode()
def read_maps(paths, checkpoint, device, query, batch_size=32):
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if weights["alphabet"] != ALPHABET:
        raise ValueError("OCR alphabet mismatch")
    model = CharacterDetector().to(device).eval()
    model.load_state_dict(weights["model"])
    turns = 4 if query else 1
    result = np.empty((len(paths), turns, len(ALPHABET), GRID, GRID), dtype=np.uint8)
    for start in tqdm(range(0, len(paths), batch_size), desc="Reading imprints", mininterval=10):
        crops, ratios = zip(*(read_crop(p) for p in paths[start:start+batch_size]))
        mask = center_mask(ratios)
        masks = np.stack([np.rot90(mask, k, axes=(-2, -1)) for k in range(turns)], 1)
        best = None
        for size in SIZES:
            scaled = np.stack([normalize_imprint(cv2.resize(x, (size, size), interpolation=cv2.INTER_AREA))
                               for x in crops])
            views = np.stack([np.rot90(scaled, k, axes=(-2, -1)) for k in range(turns)], 1)
            images = torch.from_numpy(views.reshape(-1, 1, size, size)).to(device)
            logits = model(images)
            # Counteract background downweighting used for detector training.
            logits[:, 0] += 2.6
            maps = logits.softmax(1)[:, 1:]
            if size > GRID*STRIDE:
                maps = F.max_pool2d(maps, 3, 1, 1)
            maps = F.interpolate(maps, (GRID, GRID), mode="bilinear", align_corners=False)
            best = maps if best is None else torch.maximum(best, maps)
        scores = best.cpu().numpy().reshape(len(crops), turns, len(ALPHABET), GRID, GRID)
        result[start:start+len(crops)] = np.rint(255 * scores * masks[:, :, None])
    return result


def decode(maps, threshold=.52):
    """Return one orientation's character hypotheses in approximate reading order."""
    chars = maps.argmax(0)
    scores = maps.max(0).astype(np.float32) / 255
    found = []
    for _ in range(10):
        y, x = np.unravel_index(scores.argmax(), scores.shape)
        if scores[y, x] < threshold:
            break
        found.append((int(x), int(y), ALPHABET[chars[y, x]], float(scores[y, x])))
        scores[max(y-2,0):y+3, max(x-2,0):x+3] = 0
    if not found:
        return "", 0.
    lines = []
    for x, y, char, confidence in sorted(found, key=lambda t: t[1]):
        if not lines or y - lines[-1][0][1] > 3:
            lines.append([])
        lines[-1].append((x, y, char))
    text = "/".join("".join(c for _, _, c in sorted(line)) for line in lines)
    return text, sum(c for _, _, _, c in found)
