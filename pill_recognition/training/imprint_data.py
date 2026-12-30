"""Reproduce saved V12 identifications and attach independent face comparisons."""
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pill_recognition.models import imprint_anomaly as imprint
from pill_recognition.models import keypoints_v12, registration_v12
from pill_recognition.training.anomaly_data import OUT as BASE, dependencies
from pill_recognition.training.v7_features import DATA, ROOT, Images, cached, fingerprint, ENCODER
from pill_recognition.training.v8_features import character_maps, get_device
from pill_recognition.training.v9_features import setup

OUT = BASE.parent / "imprint_anomaly"
MODEL = OUT / "selected.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gallery_data():
    return Images(DATA/"reference_gallery.csv", gallery=True)


def comparisons(paths, vectors, gallery, winners, workers):
    """Search each photo independently before appending the supplied reference faces."""
    refs = gallery.paths.ravel()
    bank = gallery.embeddings.reshape(len(refs), -1)
    ids = np.searchsorted(gallery.ids, winners)
    if (ids >= len(gallery.ids)).any() or not np.array_equal(gallery.ids[ids], winners):
        raise ValueError("Unknown predicted gallery ID")
    target_faces = (ids[..., None]*2 + np.arange(2)).reshape(len(paths), -1)
    key = hashlib.sha256(fingerprint(paths, ENCODER).encode())
    key.update(gallery.key.encode())
    key.update(json.dumps(dependencies(), sort_keys=True).encode())
    key.update(target_faces.tobytes())
    for module in (imprint, registration_v12, keypoints_v12):
        key.update(Path(module.__file__).read_bytes())

    def build():
        device = get_device()
        q_maps = character_maps(paths, True, device)
        ref_maps = character_maps(refs, False, device)[:, 0]
        top = imprint.shortlist(vectors, bank, q_maps, ref_maps)
        indices = np.column_stack([top, target_faces])
        features = imprint.extract(paths, vectors, q_maps, refs, bank, ref_maps, indices, workers)
        return np.concatenate([indices[...,None].astype(np.float32), features], axis=2)

    values = cached("imprint_facts_" + key.hexdigest(), build)
    return values[...,0].astype(int), values[...,1:]


def training(workers):
    q = Images(DATA/"train_pairs.csv")
    gallery = gallery_data()
    winners = np.repeat(q.ids, 2)[:,None]
    ids, x = comparisons(q.paths.ravel(), q.embeddings.reshape(len(winners), -1),
                         gallery, winners, workers)
    correct = ids[:, -2:][np.arange(len(ids)), np.arange(len(ids))%2]
    return ids, x, correct


def evaluation(split, workers):
    """Reuse the previous screen's fixed decisions. No new retrieval with ground truth."""
    base = json.loads((BASE/"selected.json").read_text())
    if base["depends"] != dependencies():
        raise ValueError("Upstream checksums differ from baseline")
    gallery = gallery_data()
    if split == "published":
        import tempfile
        folder = DATA/"dual_view"
        with (folder/"pairs.csv").open() as f:
            pairs = list(csv.DictReader(f))
        rows = json.loads((BASE/"test.json").read_text())["published_examples"]
        if [r["example"] for r in pairs] != [r["example"] for r in rows]:
            raise ValueError("Published examples do not match the baseline")
        with tempfile.TemporaryDirectory() as d:
            manifest = Path(d)/"published.csv"
            with manifest.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["front_path","back_path","pilltype_id"])
                for r in pairs:
                    writer.writerow([(folder/r["view_a"]).resolve(), (folder/r["view_b"]).resolve(), gallery.ids[0]])
            q = Images(manifest)
        order = np.arange(2*len(rows)).reshape(-1,2)
    else:
        with (BASE/f"{split}.csv").open() as f:
            rows = list(csv.DictReader(f))
        q = Images(DATA/f"{split}_pairs.csv")
        names = {p:i for i,p in enumerate(q.paths.ravel())}
        order = np.array([[names[ROOT/r[k]] for k in ("front", "back")] for r in rows])
        for group, idx in zip(("matched","random","lookalike"), np.split(np.arange(len(rows)), 3)):
            if (not np.array_equal(np.sort(order[idx].ravel()), np.arange(q.paths.size))
                    or any(rows[i]["condition"] != group for i in idx)):
                raise ValueError("Invalid baseline order or control frequencies")
            same = q.ids[order[idx,0]//2] == q.ids[order[idx,1]//2]
            if not np.all(same == (group == "matched")):
                raise ValueError("Wrong control product labels")
    for row in rows:
        score = float(row.get("anomaly_score", row.get("score")))
        if not np.isfinite(score) or (score >= base["threshold"]) != bool(int(row["flagged"])):
            raise ValueError("Saved scores disagree with the baseline cutoff")
    products = np.repeat([r["identified"] for r in rows], 2)
    by_image = np.argsort(order.ravel(), kind="stable")
    winners = products[by_image].reshape(q.paths.size, -1)
    ids, x = comparisons(q.paths.ravel(), q.embeddings.reshape(q.paths.size,-1), gallery, winners, workers)
    # Undo grouping by physical image before associating each occurrence with its winner.
    undo = np.argsort(by_image)
    selected = ids[:,imprint.WIDTH:].reshape(-1,2)[undo]
    if not np.array_equal(gallery.ids[selected[:,0]//2], products):
        raise ValueError("Incorrect reference after grouping reused photos")
    alt = x[order,:imprint.WIDTH]
    chosen = x[:,imprint.WIDTH:].reshape(-1,2,x.shape[-1])[undo]
    chosen = chosen.reshape(len(rows),2,2,-1)
    return SimpleNamespace(rows=rows, alt=alt, chosen=chosen, ids=ids[order,:imprint.WIDTH],
                           gallery=gallery.ids, paths=q.paths.ravel()[order])


if __name__ == "__main__":
    setup()
    training(4)
    print("Training comparisons ready", flush=True)
    evaluation("val", 4)
    print("Validation comparisons ready", flush=True)
