"""Build image-only candidate evidence for the V10 pill matcher."""
import hashlib
from pathlib import Path

import numpy as np
import torch

from pill_recognition.training.train_pill_v7 import get_device

from pill_recognition.training.v7_features import DATA, WEIGHTS, cached
from pill_recognition.training.v8_features import character_maps, OCR
from pill_recognition.training.v9_features import train_examples, maps_for, setup, v8_shortlist
from pill_recognition.training.train_imprint_v9 import REAL_OCR
from pill_recognition.training.train_claim_check import CHECKPOINT as CLAIM, upstream

WIDTH = 6
CHECKPOINT = WEIGHTS / "pill_matcher_v10.pth"


def dependencies():
    return {**upstream(), CLAIM.name: hashlib.sha256(CLAIM.read_bytes()).hexdigest()}


def shortlist(pairs, workers=4):
    """Training uses the known positive plus four hard negatives. Inference never inserts IDs."""
    setup()
    if pairs is None:
        data, candidates, visual = train_examples(workers)
        return data, candidates, visual, None
    data, head, visual, _, scores = v8_shortlist(pairs, workers, width=WIDTH)
    return data, head, visual, scores


def character_evidence(data, candidates, workers, synthetic=False):
    from pill_recognition.models import align_v10
    candidates = candidates[:, :WIDTH].copy()
    key = hashlib.sha256((OCR if synthetic else REAL_OCR).read_bytes())
    for path in (Path(align_v10.__file__), Path(__file__).parents[1]/"models/read_imprints_v8.py"):
        key.update(path.read_bytes())
    key.update((data.query.key + data.gallery.key).encode())
    key.update(candidates.tobytes())

    def build():
        if synthetic:
            ids, inverse = np.unique(candidates, return_inverse=True)
            indices = inverse.reshape(candidates.shape)
            q = character_maps(data.query.paths.ravel(), True, get_device())
            gallery = character_maps(data.gallery.paths.ravel(), False, get_device())[:, 0]
            r = gallery.reshape(-1, 2, *gallery.shape[1:])[ids].reshape(-1, *gallery.shape[1:])
        else:
            q, r, indices = maps_for(data, candidates)
        return align_v10.align(q, r, indices, workers)

    return cached("v10_align_" + key.hexdigest(), build)


def prior_margin(data, head, visual, scores, workers):
    """Recover the previous comparator margin for the two V8 finalists."""
    from pill_recognition.models.claim_check import ClaimVerifier
    from pill_recognition.training.train_claim_check import compare_finalists, differences

    ck = torch.load(CLAIM, map_location="cpu", weights_only=True)
    if ck["depends"] != upstream():
        raise ValueError("Claim verifier was trained with different upstream weights")
    _, _, tensors, margin = compare_finalists(data, head, visual[:, :2], scores[:, :2], workers)
    device = get_device()
    model = ClaimVerifier().to(device)
    model.load_state_dict(ck["model"])
    correction = differences(model, tensors, device)
    return (margin + ck["weight"]*correction).numpy()


def prepare(csv, workers=4):
    data, head, visual, scores = shortlist(csv, workers)
    evidence = np.stack([character_evidence(data, head, workers, synthetic=flag)
                         for flag in (False, True)], axis=-2)
    margin = None if scores is None else prior_margin(data, head, visual, scores, workers)
    return data, head, torch.from_numpy(evidence).float(), torch.from_numpy(visual), scores, margin
