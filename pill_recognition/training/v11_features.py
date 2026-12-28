"""V11 lookalike mining and frozen upstream predictions."""
import hashlib
from pathlib import Path

import numpy as np
import torch

from pill_recognition.models.pill_matcher_v6 import pair_scores
from pill_recognition.models.pill_matcher_v10 import StrokeMatcher, prior_scores
from pill_recognition.training.train_pill_v10 import score, support, combine
from pill_recognition.training.v7_features import DATA, ROOT, WEIGHTS, cached
from pill_recognition.training.v9_features import train_examples, setup
from pill_recognition.training.v10_features import CHECKPOINT as V10, dependencies, prepare

CHECKPOINT = WEIGHTS / "pill_matcher_v11.pth"


def upstream():
    return {**dependencies(), V10.name: hashlib.sha256(V10.read_bytes()).hexdigest()}


def similarities(embeddings, ids):
    gallery = embeddings[..., -512:]
    flat = gallery.reshape(-1, gallery.shape[-1])
    sim = gallery[ids].reshape(-1, gallery.shape[-1]) @ flat.T
    return pair_scores(sim.reshape(len(ids), 2, len(gallery), 2).transpose(0, 2, 1, 3))


def density(embeddings, candidates, neighbors=20):
    """Estimate generic visual similarity from other references, excluding self."""
    if not 0 < neighbors < len(embeddings):
        raise ValueError("Invalid reference neighborhood")
    ids, inverse = np.unique(candidates, return_inverse=True)
    scores = similarities(embeddings, ids)
    scores[np.arange(len(ids)), ids] = -np.inf
    nearest = np.partition(scores, -neighbors, axis=1)[:, -neighbors:]
    return nearest.mean(1)[inverse].reshape(candidates.shape)


def mine(embeddings, existing, count=2):
    """Add closest gallery siblings absent from the consumer's hard negatives."""
    positives, inverse = np.unique(existing[:, 0], return_inverse=True)
    closeness = similarities(embeddings, positives)[inverse]
    if count < 1 or existing.shape[1] + count > len(embeddings):
        raise ValueError("Insufficient gallery IDs")
    closeness[np.arange(len(existing))[:, None], existing] = -np.inf
    extra = np.argsort(-closeness, axis=1, kind="stable")[:, :count]
    return np.column_stack([existing, extra])


def examples(workers=4):
    setup()
    data, existing, _ = train_examples(workers)
    candidates = mine(data.gallery.embeddings, existing)
    if not np.array_equal(data.targets, candidates[:, 0]):
        raise ValueError("Wrong positive column during training")
    return data, candidates


def shortlist(csv_path, workers=4):
    """Use the previous verifier and V10 as two frozen sources of evidence."""
    ck = torch.load(V10, weights_only=True, map_location="cpu")
    if ck["depends"] != dependencies():
        raise ValueError("Incompatible V10 checkpoint")
    model = StrokeMatcher()
    model.load_state_dict(ck["model"])
    data, head, evidence, visual, scores, margin = prepare(csv_path, workers)
    base = prior_scores(scores, margin)
    v10 = combine(base, scores, support(evidence, visual), score(model, evidence, visual), **ck["mix"])
    return data, head, base, v10


def evidence(data, candidates, model, workers):
    from pill_recognition.models import local_v11
    from pill_recognition.training.train_pill_v7 import get_device
    key = hashlib.sha256(Path(local_v11.__file__).read_bytes())
    for name in ("read_imprints_v8.py", "imprint_ocr_v8.py", "align_v10.py"):
        key.update((ROOT/"models"/name).read_bytes())
    for value in model.state_dict().values():
        key.update(value.cpu().numpy().tobytes())
    key.update((data.query.key + data.gallery.key).encode())
    key.update(candidates.tobytes())

    def build():
        ids, index = np.unique(candidates, return_inverse=True)
        q = local_v11.descriptors(data.query.paths.ravel(), True, model, get_device())
        r = local_v11.descriptors(data.gallery.paths[ids].ravel(), False, model, get_device())
        return local_v11.align(q, r[:, 0], index.reshape(candidates.shape), workers)

    return torch.from_numpy(cached("v11_" + key.hexdigest(), build)).float()
