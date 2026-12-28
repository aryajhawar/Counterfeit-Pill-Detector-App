"""Extract pre-classifier texture and character maps, then align each face."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from pill_recognition.models.imprint_ocr_v8 import normalize_imprint
from pill_recognition.models.read_imprints_v8 import center_mask, read_crop
from pill_recognition.models.align_v10 import SIDE

CHANNELS = 100
SIZE = 16


@torch.inference_mode()
def descriptors(paths, query, reader, device):
    reader = reader.to(device)
    turns = 4 if query else 1
    batch = 64 // turns
    encoded = []
    for start in tqdm(range(0, len(paths), batch), desc="V11 imprint features", mininterval=15):
        crops, ratios = zip(*(read_crop(p) for p in paths[start:start+batch]))
        maps = []
        for size in ((96, 152, 208) if query else (72, 112, 164)):
            gray = [normalize_imprint(cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA))
                    for im in crops]
            image = np.stack([np.rot90(im, k) for im in gray for k in range(turns)])
            hidden = reader.net[:-1](torch.from_numpy(image[:, None]).to(device))
            logits = reader.net[-1](hidden)
            logits[:, 0] += 2.6
            probs = logits.softmax(1)[:, 1:]
            both = torch.cat((F.normalize(hidden, dim=1), probs), 1)
            pooled = F.max_pool2d(both, 3, 1, 1)
            maps.append(F.interpolate(pooled, (SIZE, SIZE), mode="bilinear", align_corners=False))
        merged = torch.stack(maps).amax(0).cpu()
        # Keep the spatial detail hidden behind low-confidence character predictions.
        masks = np.stack([np.rot90(cv2.resize(mask, (SIZE, SIZE)), k)
                          for mask in center_mask(ratios) for k in range(turns)])
        merged *= torch.from_numpy(masks[:, None])
        encoded.append((merged * 255).round().byte().numpy().reshape(len(crops), turns, CHANNELS, SIZE, SIZE))
    return np.concatenate(encoded)


def fields(planes):
    x = planes.transpose(1, 2, 0).astype(np.float32) / 255.
    h, p = x[..., :64], np.sqrt(x[..., 64:])
    # Suppress features present everywhere on this face.
    h = np.maximum(h - h.mean((0, 1)), 0)
    return np.concatenate((h, p), axis=2)


def unit(x):
    return x / np.sqrt((x*x).sum(axis=(-3, -2, -1), keepdims=True)+.25)


def normalize(x):
    return np.concatenate((unit(x[..., :64]), unit(x[..., 64:])), axis=-1)


def windows(planes):
    x = fields(planes)
    views = []
    for size in (12, 16, 20, 24):
        tile = cv2.resize(x, (size, size))
        if size == 12:
            tile = np.pad(tile, ((2, 2), (2, 2), (0, 0)))
        c = (len(tile)-SIDE)//2
        for y in (c-2, c, c+2):
            for z in (c-2, c, c+2):
                views.append(tile[y:y+SIDE, z:z+SIDE])
    return normalize(np.stack(views))


def agreement(q, r):
    """Include spatial mismatches and evidence concentrated on a few strong strokes."""
    def dot(a, b):
        return np.einsum("...c,...c->...", a, b)
    qq, rr, qr = dot(q, q), dot(r, r), dot(q, r)
    both = np.sqrt(qq * rr)
    sharp = dot(q*q, r*r) / np.sqrt((dot(q*q, q*q)+1e-9)*(dot(r*r, r*r)+1e-9))
    return np.stack([qr, qq, rr, both-qr, qq+rr-2*qr, sharp*both], axis=1)


def align(queries, references, lookup, workers):
    """Choose one rotation, shift and zoom for both descriptor types."""
    templates = normalize(np.stack([cv2.resize(fields(ref), (SIDE, SIDE)) for ref in references]))
    n, k = lookup.shape

    def one(index):
        ids = (lookup[index//2, :, None] * 2 + np.arange(2)).ravel()
        refs = templates[ids]
        views = np.concatenate([windows(p) for p in queries[index]])
        sims = views.reshape(len(views), -1) @ refs.reshape(len(refs), -1).T
        aligned = views[sims.argmax(0)]
        hidden = agreement(aligned[..., :64], refs[..., :64])
        text = agreement(aligned[..., 64:], refs[..., 64:])
        return (np.concatenate((hidden, text), axis=1) * SIDE**2).astype(np.float16)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        result = list(tqdm(pool.map(one, range(n*2)), total=n*2, desc="V11 registration", mininterval=15))
    return np.stack(result).reshape(n, 2, k, 2, 12, SIDE, SIDE).swapaxes(1, 2).copy()
