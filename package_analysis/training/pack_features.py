"""Shared ResNet-18 feature extraction and high-resolution local artwork matching."""

import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from package_analysis.models.boundary import canvas
from package_analysis.models.packaging_cnn import PackagingScreen
from package_analysis.training.pack_data import CACHE, manifest


def describe(crop):
    key, desc = cv2.SIFT_create(nfeatures=550, contrastThreshold=0.025).detectAndCompute(
        cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), None
    )
    if desc is None:
        return np.empty((0, 2), "float32"), np.empty((0, 128), "float32")
    return np.float32([k.pt for k in key]), np.sqrt(desc / (1e-8 + desc.sum(1, keepdims=True)))


def artwork(queries, refs):
    """RootSIFT votes verified by local geometric agreement within each reference."""
    cv2.setRNGSeed(42)
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=64))
    ids = [i for i, r in enumerate(refs) if len(r[0])]
    if sum(len(refs[i][0]) for i in ids) < 2:
        return np.zeros((len(queries), len(refs)))
    matcher.add([refs[i][1] for i in ids])
    matcher.train()
    results = np.zeros((len(queries), len(refs)), np.float32)
    for i, (xy, desc) in enumerate(queries):
        groups = defaultdict(list)
        if not len(desc):
            continue
        for a, b in matcher.knnMatch(desc, k=2):
            if a.distance < 0.85 * b.distance:
                groups[ids[a.imgIdx]].append((a.queryIdx, a.trainIdx))
        for j, pairs in groups.items():
            if len(pairs) < 4:
                continue
            a, b = np.array(pairs).T
            _, mask = cv2.estimateAffinePartial2D(xy[a], refs[j][0][b], ransacReprojThreshold=9)
            if mask is not None:
                match = np.unique(xy[a][mask.ravel() > 0].round(), axis=0)
                if len(match) >= 4:
                    regions = np.unique(match // 100, axis=0)
                    results[i, j] = 1 - np.exp(-(len(match) + len(regions) - 4) / 13)
    return results


def encoder():
    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    return PackagingScreen(pretrained=True).encoder.to(device).eval(), device


@torch.inference_mode()
def embed(net, device, images):
    x = torch.from_numpy(np.stack(images)[..., ::-1].copy()).permute(0, 3, 1, 2).float() / 255
    x = (x - torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]) / torch.tensor(
        [0.229, 0.224, 0.225]
    )[None, :, None, None]
    out = []
    for batch in x.split(48):
        pair = batch.to(device)
        vec = net(torch.cat([pair, pair.flip((2, 3))]))
        out.append(F.normalize(sum(vec.chunk(2))).cpu().numpy())
    return np.concatenate(out)


def views(image, mask, crop, seed):
    color = np.random.default_rng(seed).integers(30, 225, size=3)
    border = np.full_like(image, 127)
    border[:10], border[-10:] = image[:10], image[-10:]
    border[:, :10], border[:, -10:] = image[:, :10], image[:, -10:]
    bg = image.copy()
    bg[mask > 0] = 127
    return [
        canvas(crop),
        canvas(crop, color),
        cv2.resize(bg, (224, 224)),
        cv2.resize(border, (224, 224)),
    ]


def build(source):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    rows = manifest(source)
    folder = CACHE / source
    net, device = encoder()

    def process(r):
        p = str(folder / r["uid"])
        crop = cv2.imread(p + "_crop.jpg")
        im = cv2.imread(p + ".jpg")
        mask = cv2.imread(p + "_mask.png", 0)
        return views(im, mask, crop, int(r["uid"][:8], 16)), describe(crop)

    all_views, local = [], []
    with ThreadPoolExecutor(4) as pool:
        for start in range(0, len(rows), 48):
            images, points = zip(*pool.map(process, rows[start : start + 48]))
            all_views.append(
                embed(net, device, [v for group in images for v in group]).reshape(-1, 4, 512)
            )
            local.extend(points)
            print(source, start, flush=True)
    q = [v for r, v in zip(rows, local) if r["role"] == "query"]
    refs = [v for r, v in zip(rows, local) if r["role"] == "ref"]
    np.savez(
        folder / "features.npz",
        x=np.concatenate(all_views),
        local=artwork(q, refs),
        uid=[r["uid"] for r in rows],
    )


if __name__ == "__main__":
    build(sys.argv[1])
