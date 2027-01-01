"""Compare the same validation or test photographs with two different claim sources."""

import hashlib
from pathlib import Path

import numpy as np

from pill_recognition.models import imprint_anomaly as imprint
from pill_recognition.training.imprint_data import (
    BASE,
    DATA,
    Images,
    cached,
    character_maps,
    dependencies,
    evaluation,
    gallery_data,
    get_device,
    setup,
)

OUT = BASE.parent / "product"
MODEL = OUT / "selected.json"


def claimed_features(split, data, gallery, workers=4):
    """Separate supplied-ID benchmark. The front's catalog ID is the external claim."""
    q = Images(DATA / f"{split}_pairs.csv")
    locations = {p: i for i, p in enumerate(q.paths.ravel())}
    indices = np.array([[locations[p] for p in row] for row in data.paths])
    if len(locations) != q.paths.size or not np.all(
        q.ids[indices[:, 0] // 2] == [r["front_product"] for r in data.rows]
    ):
        raise ValueError("Ambiguous paths or front IDs")
    claims = q.ids[indices[:, 0] // 2]
    ids = np.searchsorted(gallery.ids, claims)
    if (ids >= len(gallery.ids)).any() or not np.array_equal(gallery.ids[ids], claims):
        raise ValueError("Missing claimed product")
    # Each query appears once in each condition. Only compute two comparisons per target.
    src = indices.ravel()
    order = src.argsort(kind="stable")
    if not np.all(np.bincount(src) == 3):
        raise ValueError("Unexpected repeats")
    selected = np.repeat(ids, 2)[order].reshape(q.paths.size, 3)
    refs = (2 * selected[..., None] + np.arange(2)).reshape(q.paths.size, -1)
    key = hashlib.sha256((q.key + gallery.key + str(sorted(dependencies().items()))).encode())
    key.update(refs.tobytes())
    for file in [__file__, imprint.__file__, imprint.local.__file__, imprint.points.__file__]:
        key.update(Path(file).read_bytes())

    def compute():
        paths = q.paths.ravel()
        bank = gallery.paths.ravel()
        device = get_device()
        return imprint.extract(
            paths,
            q.embeddings.reshape(len(paths), -1),
            character_maps(paths, True, device),
            bank,
            gallery.embeddings.reshape(len(bank), -1),
            character_maps(bank, False, device)[:, 0],
            refs,
            workers,
        )

    x = cached("product_claims_" + key.hexdigest(), compute)
    raw = x.reshape(-1, 2, x.shape[-1])[order.argsort()].reshape(len(claims), 2, 2, -1)
    return raw, ids


if __name__ == "__main__":
    setup()
    bank = gallery_data()
    for split in ("val", "test"):
        data = evaluation(split, 4)
        print(split, claimed_features(split, data, bank)[0].shape, flush=True)
