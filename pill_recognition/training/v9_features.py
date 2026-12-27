"""Build V9 comparisons from frozen V8 rankings or training-only hard negatives."""
import hashlib
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from pill_recognition.models.read_imprints_v8 import read_maps
from pill_recognition.models.pill_matcher_v8 import compare_text, combine
from pill_recognition.models.pill_matcher_v7 import v6_prior
from pill_recognition.training.train_imprint_v9 import REAL_OCR
from pill_recognition.training.train_pill_v7 import get_device
from pill_recognition.training.v7_features import ROOT, DATA, Images, Comparisons, cached
from pill_recognition.training.v8_features import inputs


def new_maps(paths, query):
    digest = hashlib.sha256(REAL_OCR.read_bytes())
    digest.update((ROOT / "pill_recognition/models/read_imprints_v8.py").read_bytes())
    digest.update(str(query).encode())
    for path in paths:
        digest.update(f"{path}:{path.stat().st_mtime_ns}\n".encode())
    return cached("v9_ocr_" + digest.hexdigest(),
                  lambda: read_maps(paths, REAL_OCR, get_device(), query, 16 if query else 48))


def setup():
    cv2.setNumThreads(1)
    torch.set_num_threads(3)


def train_examples():
    setup()
    gallery = Images(DATA / "reference_gallery.csv", gallery=True)
    train = Images(DATA / "train_pairs.csv")
    data = Comparisons(train, gallery, 5, 4, training=True)
    # V7 was fitted on these pairs. Use the earlier visual prior for training
    # so the comparison head cannot simply learn V7's in-sample success.
    return data, data.candidates, v6_prior(data.features).numpy()


def v8_shortlist(csv_path, workers=3):
    """Keep the exact V8 order, including the gallery-wide OCR additions."""
    data, visual, refs, queries, lookup, candidates = inputs(csv_path, DATA / "reference_gallery.csv", workers)
    text, _ = compare_text(queries, refs, lookup, workers)
    scores, _ = combine(visual, text)
    ranking = np.argsort(-scores, axis=1, kind="stable")
    head = np.take_along_axis(candidates, ranking, axis=1)
    indices = np.arange(len(head))[:, None], ranking[:, :2]
    return data, head, visual[indices], text[indices], scores[indices]


def maps_for(data, candidates):
    ids, lookup = np.unique(candidates, return_inverse=True)
    query = new_maps(data.query.paths.ravel(), True)
    refs = new_maps(data.gallery.paths[ids].ravel(), False)[:, 0]
    return query, refs, lookup.reshape(candidates.shape)


if __name__ == "__main__":
    data, candidates, visual = train_examples()
    maps_for(data, candidates)
    data, head, *_ = v8_shortlist(DATA/"val_pairs.csv")
    maps_for(data, head[:, :2])


def head_inputs(data, candidates, visual, workers, training=False):
    from pill_recognition.models.compare_v9 import register, comparison_inputs
    # Store the derived features only. Rebuild if a source, model or candidate changes.
    key = hashlib.sha256(REAL_OCR.read_bytes())
    for name in ("pill_recognition/models/compare_v9.py", "pill_recognition/models/pill_matcher_v8.py", "pill_recognition/models/read_imprints_v8.py",
                 "pill_recognition/training/v9_features.py"):
        key.update((ROOT / name).read_bytes())
    key.update((data.query.key + data.gallery.key).encode())
    key.update(candidates.tobytes())
    key.update(visual.tobytes())

    def build():
        query, refs, lookup = maps_for(data, candidates)
        aligned = register(query, refs, lookup, workers)
        count = len(candidates)
        batches = []
        # A training pair competes with each of the closest wrong identities.
        # At inference there are exactly two candidates, both from V8.
        for j in range(1, candidates.shape[1]):
            pairs = np.tile([0, j], (count, 1))
            for start in range(0, count, 48):
                sl = slice(start, start + 48)
                subset = (aligned[0][sl], aligned[1], aligned[2][sl])
                m, f = comparison_inputs(subset, lookup[sl], visual[sl], pairs[sl])
                batches.append(torch.cat([f, m.flatten(3)], -1).numpy())
        return np.concatenate(batches)

    if not training and candidates.shape[1] != 2:
        raise ValueError("Expected exactly two V8 finalists")
    features = torch.from_numpy(cached("v9_head_" + key.hexdigest(), build))
    return features[..., 8:].reshape(len(features), 2, 2, 7, 14, 14), features[..., :8]
