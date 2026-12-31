"""Attach alternate reference pixels to the full V12 gallery without adding new labels."""

import csv
from types import SimpleNamespace

import numpy as np

from pill_recognition.models.multiscale_v7 import MultiScaleEncoder
from pill_recognition.models.rx_match import encode, pool, similarities
from pill_recognition.scripts.evaluate_pill_v12 import load_matcher
from pill_recognition.training.rx_rank import CACHE, DATA, candidates, setup
from pill_recognition.training.train_pill_v7 import get_device
from pill_recognition.training.train_pill_v12 import predict
from pill_recognition.training.v7_features import ENCODER, Images
from pill_recognition.training.v12_features import features, keypoints


def references(gallery):
    with (CACHE / "matches.csv").open() as f:
        accepted = {r["pilltype_id"] for r in csv.DictReader(f) if r["status"] == "accepted"}
    paths = gallery.paths.copy()
    mask = np.array([k in accepted for k in gallery.ids])
    for idx in np.flatnonzero(mask):
        paths[idx] = [CACHE / "faces" / f"{gallery.ids[idx]}_{s}.png" for s in range(2)]
    return paths, mask


def bank(gallery, net, device):
    paths, mask = references(gallery)
    base = gallery.embeddings.copy()
    base[mask] = encode(paths[mask].ravel(), net, device, False).reshape(-1, 2, 896)
    return paths, base


def compare(q, gallery, ids, local, points, net, device, ref_color, ref_detail):
    matcher, _ = load_matcher()
    printed, color = predict(matcher, local)
    detail = encode(q.paths.ravel(), net, device).reshape(-1, 2, 896)
    data = np.concatenate(
        [
            similarities(q.embeddings, gallery.embeddings[ids]),
            similarities(q.embeddings, ref_color[ids]),
            similarities(detail, ref_detail[ids]),
            local[..., :16].float().numpy(),
            np.log1p(points.numpy()),
            printed.numpy()[..., None],
            color.numpy()[..., None],
        ],
        axis=-1,
    )
    # Do not encode whether RxImage covered a product, or use the NDC as a feature.
    return pool(data).astype(np.float32)


def build():
    setup()
    device = get_device()
    net = MultiScaleEncoder(ENCODER).eval().to(device)
    gallery = Images(DATA / "reference_gallery.csv", gallery=True)
    paths, ref_color = bank(gallery, net, device)
    print("Encoding gallery", flush=True)
    detail = encode(paths.ravel(), net, device).reshape(-1, 2, 896)
    np.savez(CACHE / "gallery.npz", color=ref_color, detail=detail)
    for split in ("train", "val", "test"):
        q = Images(DATA / f"{split}_pairs.csv")
        raw = candidates(split)
        if not np.array_equal(raw["gallery"], gallery.ids) or not np.array_equal(
            raw["query"], q.paths.astype(str)
        ):
            raise ValueError("Old candidate cache")
        ids = raw["ids"]
        data = SimpleNamespace(query=q, gallery=gallery)
        print("Comparing", split, flush=True)
        local = features(data, ids, 4)
        points = keypoints(data, ids, 4)
        x = compare(q, gallery, ids, local, points, net, device, ref_color, detail)
        np.savez(
            CACHE / f"{split}.npz",
            x=x,
            scores=raw["scores"],
            labels=q.ids.astype(str),
            names=gallery.ids[ids].astype(str),
        )
        print(split, x.shape, flush=True)


if __name__ == "__main__":
    build()
