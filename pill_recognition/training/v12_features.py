"""V12 training and validation inputs, with disjoint label access during inference."""
import hashlib
from pathlib import Path

import torch

from pill_recognition.models import registration_v12, keypoints_v12
from pill_recognition.scripts.evaluate_pill_v11 import scored_candidates
from pill_recognition.training.v7_features import DATA, WEIGHTS, cached
from pill_recognition.training.v11_features import CHECKPOINT as V11, upstream, examples

CHECKPOINT = WEIGHTS / "pill_matcher_v12.pth"


def dependencies():
    return {**upstream(), V11.name: hashlib.sha256(V11.read_bytes()).hexdigest()}


def cache_key(data, ids):
    digest = hashlib.sha256(Path(registration_v12.__file__).read_bytes())
    digest.update((data.query.key + data.gallery.key).encode())
    digest.update(ids.tobytes())
    return "v12_" + digest.hexdigest()


def features(data, ids, workers):
    def compute():
        return registration_v12.register(data.query.paths, data.gallery.paths[ids], workers)
    return torch.from_numpy(cached(cache_key(data, ids), compute))


def keypoints(data, ids, workers):
    digest = hashlib.sha256(Path(keypoints_v12.__file__).read_bytes())
    digest.update(cache_key(data, ids).encode())

    def compute():
        return keypoints_v12.geometry(data.query.paths, data.gallery.paths[ids], workers)

    return torch.from_numpy(cached("geometry12_" + digest.hexdigest(), compute))


def training_inputs(workers):
    train, candidates = examples(workers)
    val, head, _, prior = scored_candidates(DATA/"val_pairs.csv", workers=workers)
    if set(train.query.ids) & set(val.query.ids):
        raise ValueError("Consumer training and validation products overlap")
    return (features(train, candidates, workers), features(val, head, workers),
            keypoints(val, head, workers), head == val.targets[:, None], prior)
