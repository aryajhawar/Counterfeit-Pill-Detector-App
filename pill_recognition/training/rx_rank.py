"""Dual-view RxImage reranking over frozen ePillID candidates."""

import numpy as np

from pill_recognition.scripts.evaluate_pill_v12 import evidence
from pill_recognition.training.v7_features import DATA, ROOT
from pill_recognition.training.v9_features import setup
from pill_recognition.training.v12_features import examples

OUT = ROOT / "evaluation/rx_rank"
CACHE = DATA / "rx_rank"
RX = ROOT / "data/raw/rximage"


def candidates(split):
    setup()
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{split}_candidates.npz"
    if not path.exists():
        if split == "train":
            data, ids = examples(4)
            scores = np.zeros_like(ids, dtype=float)
        else:
            data, ids, _, scores, *_ = evidence(DATA / f"{split}_pairs.csv")
        np.savez(
            path,
            ids=ids,
            scores=scores,
            gallery=data.gallery.ids.astype(str),
            query=data.query.paths.astype(str),
        )
    return np.load(path)


if __name__ == "__main__":
    for part in ("train", "val", "test"):
        print(part, candidates(part)["ids"].shape, flush=True)
