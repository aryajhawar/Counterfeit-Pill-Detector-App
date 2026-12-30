"""Align existing scores by identity and input photo before training the new gate."""
import csv
import json
from types import SimpleNamespace

import numpy as np

from pill_recognition.models.adaptive import features, quality
from pill_recognition.training import imprint_data, surface_data
from pill_recognition.training.imprint_data import digest

BASE = imprint_data.BASE
PRINT = imprint_data.OUT
SURFACE = surface_data.OUT
OUT = BASE.parent/"adaptive"
MODEL = OUT/"selected.json"


def dependencies():
    return {d.name:digest(d/"selected.json") for d in (BASE,PRINT,SURFACE)}


def joined(split,workers):
    if split not in ("val","test","published"):
        raise ValueError("Unknown split")
    imp = imprint_data.evaluation(split,workers)
    surf = surface_data.evaluation(split)
    if not np.array_equal(imp.paths,surf.paths):
        raise ValueError("Unaligned photographs")
    with (SURFACE/f"{split}.json").open() as f:
        report = json.load(f)
    if report["model_sha256"] != digest(SURFACE/"selected.json"):
        raise ValueError("Surface model changed")
    if split=="published":
        rows = report["examples"]
        keys = ("example","source","product","label","identified")
    else:
        with (SURFACE/f"{split}.csv").open() as f:
            rows = list(csv.DictReader(f))
        keys = ("condition","front","back","front_product","back_product","identified")
    for a,b,c in zip(imp.rows,surf.rows,rows,strict=True):
        if any(a[k]!=b[k] or a[k]!=c[k] for k in keys):
            raise ValueError("Unaligned model rows")
        if (float(a.get("anomaly_score",a.get("score")))!=float(b["baseline_score"])
                or float(b["anomaly_score"])!=float(c["imprint_score"])):
            raise ValueError("Inconsistent branch scores")
    gaps = np.array([float(r["ranking_gap"]) for r in imp.rows])
    pixels = {p:quality(p) for p in set(imp.paths.flat)}
    q = np.stack([[pixels[p] for p in pair] for pair in imp.paths])
    heads = json.loads(imprint_data.MODEL.read_text())["heads"]
    surface_heads = json.loads(surface_data.MODEL.read_text())["heads"]
    return SimpleNamespace(rows=rows,paths=imp.paths,
                           raw=features(imp,surf,heads,surface_heads,gaps,q))


def product_folds(rows, k=6):
    """Hold out two product groups. A product from either side cannot enter fit."""
    products = np.array([(r["front_product"],r["back_product"]) for r in rows])
    unique = np.unique(products)
    if len(unique)<k or k<3:
        raise ValueError("Insufficient product groups")
    values = np.random.default_rng(731).permutation(len(unique))%k
    folds = values[np.searchsorted(unique,products)]
    for a in range(k):
        for b in range(a+1,k):
            blocked = (folds==a)|(folds==b)
            train = np.flatnonzero(~blocked.any(1))
            held = np.flatnonzero(blocked.all(1))
            if np.intersect1d(products[train],products[held]).size:
                raise ValueError("Shared product across folds")
            yield train,held
