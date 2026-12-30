"""Look for specific strokes and character evidence supporting a different pill face."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import cv2
import numpy as np
import torch
from tqdm import tqdm

from pill_recognition.models import keypoints_v12 as points
from pill_recognition.models import registration_v12 as local
from pill_recognition.models.pill_matcher_v8 import gallery_descriptor
from pill_recognition.scripts.evaluate_pill_v12 import load_matcher

VISUAL, TEXT = 10, 5
WIDTH = VISUAL + TEXT


def shortlist(query, gallery, q_maps, g_maps):
    """Independent retrieval for one face at a time. Indices refer to individual faces."""
    refs = np.stack([gallery_descriptor(x) for x in g_maps])
    result = []
    for i in range(0, len(query), 32):
        maps = q_maps[i:i+32]
        desc = np.stack([gallery_descriptor(m) for turns in maps for m in turns])
        corr = (desc @ refs.T).reshape(len(maps), 4, -1)
        visual = query[i:i+32, -512:] @ gallery[:, -512:].T
        first = np.argsort(-visual, axis=1, kind="stable")[:, :VISUAL]
        text = corr.max(1) - .4*corr.mean(1) + .2*visual
        np.put_along_axis(text, first, -np.inf, axis=1)
        extra = np.argsort(-text, axis=1, kind="stable")[:, :TEXT]
        result.append(np.column_stack([first, extra]))
    return np.vstack(result)


def ocr_windows(maps):
    """Allow translations and scale changes, keeping every character on one transform."""
    views = []
    for m in maps:
        image = np.sqrt(m.transpose(1, 2, 0).astype(np.float32)/255)
        for size in (8, 10, 12):
            scaled = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
            if size == 8:
                scaled = np.pad(scaled, ((1,1), (1,1), (0,0)))
            shift = (len(scaled)-8)//2
            for y in (shift-1, shift, shift+1):
                for x in (shift-1, shift, shift+1):
                    views.append(scaled[y:y+8,x:x+8])
    x = np.stack(views).reshape(len(views), -1)
    return x / np.sqrt((x*x).sum(1, keepdims=True)+1)


def ocr_evidence(windows, references):
    refs = references.reshape(len(references), -1)
    sims = windows @ refs.T
    best = sims.argmax(0)
    aligned = windows[best].reshape(references.shape)
    overlap = (aligned * references).sum(3)
    energy = np.sqrt((aligned**2).sum(3) * (references**2).sum(3))
    # Shared foreground at the same location with conflicting character identity.
    conflict = energy - overlap
    missing = np.maximum(references**2 - aligned**2, 0).sum(3)
    extra = np.maximum(aligned**2 - references**2, 0).sum(3)
    return np.column_stack([sims.max(0), sims.max(0)-sims.mean(0),
                            conflict.sum((1,2)), conflict.max((1,2)),
                            missing.sum((1,2)), extra.sum((1,2)),
                            missing.max((1,2)), extra.max((1,2))])


def stroke_evidence(raw):
    """Compare local stroke support in a 4 by 4 grid after V12 alignment."""
    maps = raw[:, local.STATS:].reshape(-1, 4, 4, 6, 4, 6)
    a, b = maps[:, ::2], maps[:, 1::2]
    dot = (a*b).sum((3,5))
    qa, rb = (a*a).sum((3,5)), (b*b).sum((3,5))
    match = dot / np.sqrt((qa+.5)*(rb+.5))
    lost = (1-match) * rb / (rb + 2)
    added = (1-match) * qa / (qa + 2)
    return np.column_stack([v for x in (lost, added)
                            for v in (x.mean((2,3)), x.max((2,3)))])


def extract(paths, vectors, maps, ref_paths, gallery, ref_maps, indices, workers):
    """Compute the same measurements for alternative faces and V12's top product."""
    cv2.setNumThreads(1)
    model, _ = load_matcher()

    @lru_cache(maxsize=4500)
    def reference(j):
        p = ref_paths[j]
        chars = np.sqrt(ref_maps[j].transpose(1,2,0).astype(np.float32)/255)
        grid = cv2.resize(chars, (8,8), interpolation=cv2.INTER_AREA)
        return local.reference(p), points.describe(p), grid/np.sqrt((grid**2).sum()+.5)

    def one(i):
        q = local.query(paths[i])
        kp = points.describe(paths[i])
        ids, inverse = np.unique(indices[i], return_inverse=True)
        refs, keys, grids = zip(*(reference(j) for j in ids))
        raw = np.stack([local.compare(q, r) for r in refs])
        geom = np.log1p([points.consistency(kp, k) for k in keys])
        ocr = ocr_evidence(ocr_windows(maps[i]), np.stack(grids))
        sims = [(vectors[i, a:b] * gallery[ids, a:b]).sum(1)
                for a,b in ((0,128),(128,384),(384,896))]
        features = np.column_stack([raw[:, :12], geom, ocr, stroke_evidence(raw), *sims])
        return raw[inverse], features[inverse]

    result = []
    with ThreadPoolExecutor(max_workers=workers) as pool, torch.inference_mode():
        for start in tqdm(range(0, len(paths), 32), desc="Comparing imprint alternatives", mininterval=10):
            rows = pool.map(one, range(start, min(len(paths), start+32)))
            raw, features = zip(*rows)
            printed, _ = model(torch.from_numpy(np.stack(raw)))
            result.append(np.concatenate([np.stack(features), printed.numpy()[...,None]], axis=-1))
    return np.concatenate(result).astype(np.float32)
