"""Order-independent visual measurements from the frozen V12 identification pipeline."""
import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from pill_recognition.models.pill_matcher_v7 import assignments
from pill_recognition.models.registration_v12 import STATS
from pill_recognition.scripts.evaluate_pill_v12 import evidence, load_matcher
from pill_recognition.training.train_pill_v12 import predict
from pill_recognition.training.v12_features import CHECKPOINT, dependencies, examples, features, keypoints
from pill_recognition.training.v7_features import DATA, ROOT, WEIGHTS

VISUAL = WEIGHTS / "pill_visual_screen.pth"
AUTH = WEIGHTS / "pill_authenticity.pth"


def fingerprint():
    files = [CHECKPOINT, DATA/"reference_gallery.csv"]
    return {**dependencies(), **{p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}


def measurements(query, references, local, printed, color, points):
    """Compare both one-to-one assignments. Keep weak-side evidence after pooling."""
    sims = []
    for start, end in ((0, 128), (128, 384), (384, 896)):
        sims.append(query[:, None, :, start:end] @ references[..., start:end].transpose(-1, -2))
    measures = torch.cat([local[..., :STATS].float(), torch.log1p(points),
                          torch.stack([printed, color, *sims], -1)], -1)
    # Use the same alignment across all channels. Average tied assignments.
    match = 10*sims[-1] + printed + color
    weights = assignments(match).softmax(-1)
    direct = torch.stack([measures[:, :, 0, 0], measures[:, :, 1, 1]], 2)
    cross = torch.stack([measures[:, :, 0, 1], measures[:, :, 1, 0]], 2)
    def pool(pair):
        return torch.cat([pair.amin(2), pair.amax(2)], -1)
    result = weights[..., :1]*pool(direct) + weights[..., 1:]*pool(cross)
    if not torch.isfinite(result).all():
        raise ValueError("Invalid screen features")
    return result


def compare(data, ids, local, printed, color, points):
    q = torch.from_numpy(data.query.embeddings)
    g = torch.from_numpy(data.gallery.embeddings[ids])
    return measurements(q, g, local, printed, color, points)


def training(workers):
    data, ids = examples(workers)
    model, _ = load_matcher()
    local = features(data, ids, workers)
    x = compare(data, ids, local, *predict(model, local), keypoints(data, ids, workers))
    return x, data.query.ids


def ranked(path, workers, with_embeddings=False):
    data, ids, _, scores, local, printed, color, points = evidence(path, workers=workers)
    x = compare(data, ids, local, printed, color, points)
    order = np.argsort(-scores, axis=1, kind="stable")
    ix = np.arange(len(ids))[:, None], order
    ids, scores, x = ids[ix], scores[ix], x[ix]
    gaps = scores[:, 0] - scores[:, 1]
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite V12 result")
    batch = data.gallery.ids[ids], gaps, x
    if with_embeddings:
        return batch, data.query.embeddings, data.gallery.embeddings
    return batch


def unlabeled(pairs, workers, with_embeddings=False):
    # The legacy dataset loader needs a valid ID to compute evaluation targets.
    # No real label or claim enters retrieval and no training targets are inserted.
    with (DATA/"reference_gallery.csv").open() as f:
        placeholder = next(csv.DictReader(f))["pilltype_id"]
    with TemporaryDirectory() as folder:
        path = Path(folder)/"inference.csv"
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["front_path", "back_path", "pilltype_id"])
            for a, b in pairs:
                writer.writerow([Path(a).resolve(), Path(b).resolve(), placeholder])
        return ranked(path, workers, with_embeddings)
