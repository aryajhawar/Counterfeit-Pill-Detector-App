"""Cache masked visual features. A single path handles training and new photos."""

import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from package_analysis.models.pack_interior import (
    aligned,
    foreground,
    interior,
    keypoints,
)
from package_analysis.models.pack_tokens import Tokens
from package_analysis.scripts.stress_verification import change
from package_analysis.training.generalization.data import WORK, photo, rows_for
from package_analysis.training.pack_data import CACHE
from package_analysis.training.pack_features import encoder


def normalize(images, size):
    x = np.stack([cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA) for im in images])
    x = torch.from_numpy(x[..., ::-1].copy()).float().permute(0, 3, 1, 2) / 255
    return (x - torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]) / torch.tensor(
        [0.229, 0.224, 0.225]
    )[None, :, None, None]


def altered(row, seed, hard):
    im = photo(row)
    mask = cv2.imread(str(CACHE / row["source"] / (row["uid"] + "_mask.png")), 0)
    im = change(im, mask, seed)
    if hard:
        # Simulate a partial or washed-out package on mobile validation data only.
        h, w = im.shape[:2]
        rng = np.random.default_rng(seed)
        x, y = rng.uniform(0.24, 0.76, size=2) * [w, h]
        cv2.ellipse(
            im, (int(x), int(y)), (int(0.16 * w), int(0.22 * h)), 35, 0, 360, (150,) * 3, -1
        )
        im = cv2.resize(cv2.resize(im, (w // 4, h // 4), interpolation=cv2.INTER_AREA), (w, h))
        im = np.uint8((im.astype(float) / 255) ** rng.uniform(0.6, 1.8) * 255)
    return im


def subset(name):
    if name in ("mobile", "extra", "pharmassist"):
        return rows_for(name)
    if name not in ("hard", "stress_mobile", "stress_pharmassist"):
        raise ValueError(name)
    source = "pharmassist" if name.endswith("pharmassist") else "mobile"
    split = "external" if source == "pharmassist" else "val" if name == "hard" else "test"
    return [r for r in rows_for(source) if r["role"] == "query" and r["split"] == split]


class Extractor:
    def __init__(self):
        cv2.setNumThreads(1)
        torch.set_num_threads(2)
        self.net, self.device = encoder()
        self.net = self.net.to(dtype=torch.float32 if self.device == "cpu" else torch.float16)
        self.tokens = Tokens(self.device)

    @torch.inference_mode()
    def batch(self, images):
        images = list(map(interior, images))
        _, grid = self.tokens(normalize(images, 252))

        def locate(item):
            im, t = item
            mask = foreground(t, im.shape)
            return aligned(im, mask), mask

        with ThreadPoolExecutor(3) as pool:
            crops, masks = zip(*pool.map(locate, zip(images, grid.cpu().numpy())))
            jobs = [pool.submit(keypoints, im, mask) for im, mask in zip(images, masks)]
            x = normalize(crops, 224).to(self.device, dtype=self.tokens.dtype)
            cls, patch = self.tokens(torch.cat([x, x.flip((2, 3))]))
            pooled = F.normalize(patch.mean((1, 2)))
            res = F.normalize(self.net(torch.cat([x, x.flip((2, 3))])).float())

            def mean(tensor):
                return F.normalize(sum(tensor.chunk(2))).cpu().numpy()

            features = np.concatenate([mean(res), mean(cls), mean(pooled)], axis=1)
            return features, [job.result() for job in jobs], crops


def build(extractor, name):
    rows = subset(name)
    folder = WORK / name
    folder.mkdir(exist_ok=True, parents=True)

    def read(i):
        if name == "hard" or name.startswith("stress"):
            return altered(rows[i], i + 432, name == "hard")
        return photo(rows[i])

    for start in range(0, len(rows), 16):
        batch = rows[start : start + 16]
        paths = [folder / (r["uid"] + ".npz") for r in batch]
        if all(p.exists() for p in paths):
            continue
        x, local, _ = extractor.batch([read(start + i) for i in range(len(batch))])
        for p, f, (xy, desc) in zip(paths, x, local):
            if not np.isfinite(f).all():
                raise ValueError("Non-finite backbone output")
            np.savez(p, x=f, xy=xy, desc=desc)
        print(name, start, len(rows), flush=True)


if __name__ == "__main__":
    extractor = Extractor()
    for name in sys.argv[1:]:
        build(extractor, name)
