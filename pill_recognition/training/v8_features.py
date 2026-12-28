"""Extract V8 character maps and visual evidence, keeping ground truth out of retrieval."""
import hashlib
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from pill_recognition.models.read_imprints_v8 import read_maps
from pill_recognition.models.pill_matcher_v7 import PillMatcherV7, v6_prior
from pill_recognition.models.pill_matcher_v8 import retrieve_extra
from pill_recognition.training.v7_features import (cache_path, ROOT, WEIGHTS, ENCODER, Comparisons, Images, cached,
                                  local_features, candidate_features)
from pill_recognition.training.train_pill_v7 import get_device, predict, CHECKPOINT

OCR = WEIGHTS / "imprint_ocr_v8_final.pth"


def character_maps(paths, query, device):
    digest = hashlib.sha256(OCR.read_bytes())
    for file in ("imprint_ocr_v8.py", "read_imprints_v8.py"):
        digest.update((ROOT / "models" / file).read_bytes())
    digest.update(str(query).encode())
    for path in paths:
        digest.update(f"{cache_path(path)}:{path.stat().st_mtime_ns}\n".encode())
    key = "ocr_" + digest.hexdigest()
    return cached(key, lambda: read_maps(paths, OCR, device, query, 16 if query else 48))


def inputs(pairs, gallery_csv, workers):
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    device = get_device()
    ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if hashlib.sha256(ENCODER.read_bytes()).hexdigest() != ck["encoder_sha256"]:
        raise ValueError("V5 encoder differs from V7 training")
    gallery = Images(gallery_csv, gallery=True)
    query = Images(pairs)
    data = Comparisons(query, gallery, ck["shortlist"], workers)
    model = PillMatcherV7()
    model.load_state_dict(ck["model"])
    model.to(device)

    def score(batch):
        return (v6_prior(batch.features) + ck["weight"] * predict(model, batch, device)).numpy()

    visual = score(data)
    ref_maps = character_maps(gallery.paths.ravel(), False, device)[:, 0]
    q_maps = character_maps(query.paths.ravel(), True, device)
    extra = retrieve_extra(q_maps, ref_maps, query.embeddings, gallery.embeddings, data.candidates)
    if extra.shape[1]:
        local = local_features(query, gallery, extra, workers)
        features, patches = candidate_features(query, gallery, extra, local)
        additions = score(SimpleNamespace(features=features, patches=patches))
        visual = np.concatenate([visual, additions], axis=1)
    candidates = np.column_stack([data.candidates, extra])
    ids, lookup = np.unique(candidates, return_inverse=True)
    selected = ref_maps.reshape(len(gallery.ids), 2, *ref_maps.shape[1:])[ids]
    return data, visual, selected.reshape(-1, *ref_maps.shape[1:]), q_maps, lookup.reshape(candidates.shape), candidates
