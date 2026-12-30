"""Collect interior-only measurements for the existing product splits and controls."""
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pill_recognition.models import surface
from pill_recognition.training.anomaly_data import controls
from pill_recognition.training.imprint_data import OUT as BASE, digest
from pill_recognition.training.train_pill_v7 import get_device
from pill_recognition.training.v7_features import DATA, ROOT, ENCODER, cached
from pill_recognition.training.v9_features import setup

OUT = BASE.parent/"surface"
MODEL = OUT/"selected.json"


def gallery():
    with (DATA/"reference_gallery.csv").open() as f:
        rows = list(csv.DictReader(f))
    products = {}
    for row in rows:
        products.setdefault(row["pilltype_id"], {})[row["is_front"]] = ROOT/row["resolved_path"]
    return {k:(v["True"],v["False"]) for k,v in products.items()}


def descriptors(*arrays):
    paths = sorted(set(p for arr in arrays for p in arr.flat))
    key = hashlib.sha256(Path(surface.__file__).read_bytes())
    key.update(digest(ENCODER).encode())
    for path in paths:
        key.update(path.read_bytes())
    vectors = cached("surface_"+key.hexdigest(), lambda: surface.extract(paths,ENCODER,get_device()))
    lookup = {p:i for i,p in enumerate(paths)}
    return [vectors[np.array([lookup[p] for p in arr.flat]).reshape(arr.shape)] for arr in arrays]


def training():
    q, front, back = controls("train")
    bank = gallery()
    refs = np.array([bank[k] for k in q.ids])
    query, ref = descriptors(q.paths,refs)
    return SimpleNamespace(front=front,back=back,paths=q.paths,query=query,ref=ref)


def evaluation(split):
    if split == "published":
        folder = DATA/"dual_view"
        with (folder/"pairs.csv").open() as f:
            items = list(csv.DictReader(f))
        rows = json.loads((BASE/"published.json").read_text())["examples"]
        if [(r["example"],r["label"]) for r in rows] != [(r["example"],r["published_label"]) for r in items]:
            raise ValueError("Published rows do not match manifest")
        paths = np.array([[(folder/r[k]).resolve() for k in ("view_a","view_b")] for r in items])
    else:
        with (BASE/f"{split}.csv").open() as f:
            rows = list(csv.DictReader(f))
        paths = np.array([[ROOT/r[k] for k in ("front","back")] for r in rows])
        q, front, back = controls(split)
        expected = np.column_stack([q.paths[front,0], q.paths[back,1]])
        groups = np.repeat(["matched","random","lookalike"],len(q.paths))
        if not np.array_equal(paths,expected) or not np.array_equal(groups,[r["condition"] for r in rows]):
            raise ValueError("Mismatched control pairs or labels")
    report = json.loads((BASE/f"{split}.json").read_text())
    if report["model_sha256"] != digest(BASE/"selected.json"):
        raise ValueError("Mismatched imprint results")
    bank = gallery()
    refs = np.array([bank[r["identified"]] for r in rows])
    query, ref = descriptors(paths,refs)
    return SimpleNamespace(rows=rows,paths=paths,query=query,ref=ref)


def probes(paths):
    """One altered crop per source in training. No image files written."""
    key = hashlib.sha256(Path(surface.__file__).read_bytes())
    for p in paths.flat:
        key.update(p.read_bytes())

    def build():
        return np.stack([surface.describe(surface.perturb(surface.interior(p),
                         surface.MARKS[i%3],seed=1901+i)) for i,p in enumerate(paths.flat)])
    return cached("surface_probes_"+key.hexdigest(),build)


if __name__ == "__main__":
    setup()
    train = training()
    print("Training",train.query.shape, probes(train.paths).shape,flush=True)
    print("Validation",evaluation("val").query.shape,flush=True)
