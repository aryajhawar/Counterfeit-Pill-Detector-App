"""Recover unlabeled face pixels only, aligned to known reference pairs."""

import csv
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from pill_recognition.training.rx_rank import CACHE, DATA, ROOT, RX, setup


def cropped(img):
    y, x = [np.flatnonzero(img.mean(axis=a) > 3) for a in ((1, 2), (0, 2))]
    return img[y[0] : y[-1] + 1, x[0] : x[-1] + 1]


def recover(ref, canvas, exclude=None):
    """Estimate scale by normalized template correlation, then refine the peak."""
    h, w = ref.shape[:2]
    gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    image = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(image, (300, 225), interpolation=cv2.INTER_AREA)
    best = (-1, None)
    for width in range(120, 265, 4):
        height = round(width * h / w)
        if height > 215:
            break
        tile = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)
        response = cv2.matchTemplate(small, tile, cv2.TM_CCOEFF_NORMED)
        if exclude is not None:
            cx, cy = exclude / 2
            cv2.circle(response, (round(cx - width / 2), round(cy - height / 2)), 60, -1, -1)
        _, score, _, (x, y) = cv2.minMaxLoc(response)
        if score > best[0]:
            best = (score, (2 * x, 2 * y, 2 * width, 2 * height))
    return best


def register(row):
    key, paths, src = row
    image = cv2.imread(str(src))
    if image is None or image.shape[:2] != (525, 600):
        return key, 0, 0, "layout"
    refs = [cropped(cv2.imread(str(p))) for p in paths]
    matches = [recover(ref, image[:450]) for ref in refs]
    scores = [float(s) for s, _ in matches]
    if min(scores) < 0.76:
        return key, *scores, "low_correlation"
    boxes = np.array([b for _, b in matches])
    centers = boxes[:, :2] + boxes[:, 2:] / 2
    if np.linalg.norm(centers[0] - centers[1]) < 100:
        i = int(np.argmin(scores))
        score, box = recover(refs[i], image[:450], centers[1 - i])
        if score < 0.76:
            return key, *scores, "same_face"
        boxes[i] = box
        scores[i] = score
    for i, (x, y, w, h) in enumerate(boxes):
        pad = max(w, h)
        frame = np.zeros((pad, pad, 3), np.uint8)
        dx, dy = (pad - w) // 2, (pad - h) // 2
        frame[dy : dy + h, dx : dx + w] = image[y : y + h, x : x + w]
        if not cv2.imwrite(str(CACHE / "faces" / f"{key}_{i}.png"), frame):
            raise OSError("Failed to save RxImage face")
    return key, *scores, "accepted"


def build():
    setup()
    (CACHE / "faces").mkdir(exist_ok=True, parents=True)
    with (RX / "table.csv").open(encoding="utf-8-sig") as stream:
        lookup = {
            row["ndc11"] + "_" + row["rxnavImageFileName"][-12:-4]: RX / row["RXNAV 600"]
            for row in csv.DictReader(stream)
        }
    items = []
    with (DATA / "reference_pairs.csv").open() as stream:
        for r in csv.DictReader(stream):
            key = r["pilltype_id"]
            if key in lookup:
                items.append((key, [ROOT / r[k] for k in ("front_path", "back_path")], lookup[key]))
    with ThreadPoolExecutor(5) as pool:
        result = list(pool.map(register, items))
    with (CACHE / "matches.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["pilltype_id", "front_corr", "back_corr", "status"])
        w.writerows(result)
    print(len(lookup), len(items), sum(r[-1] == "accepted" for r in result))


if __name__ == "__main__":
    build()
