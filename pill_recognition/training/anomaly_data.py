"""Reproducible cross-product controls, built independently within each split."""
import csv
import hashlib

import numpy as np
from scipy.optimize import linear_sum_assignment

from pill_recognition.models.authenticity import VISUAL_TASK, load_head
from pill_recognition.training.screen_features import DATA, ROOT, VISUAL, fingerprint
from pill_recognition.training.v7_features import Images


def partners(ids, embeddings):
    """Use every back exactly once per condition. Neighbors use only the front."""
    ids = np.asarray(ids)
    same = ids[:, None] == ids[None, :]
    similarity = embeddings[:, 0, -512:] @ embeddings[:, 0, -512:].T
    random = np.random.default_rng(731).random(same.shape)
    result = []
    for cost in (random, -similarity):
        _, index = linear_sum_assignment(np.where(same, np.inf, cost))
        if same[np.arange(len(ids)), index].any():
            raise ValueError("Cannot pair different products")
        result.append(index)
    return tuple(result)


def controls(split):
    query = Images(DATA / f"{split}_pairs.csv")
    random, hard = partners(query.ids, query.embeddings)
    back = np.concatenate([np.arange(len(random)), random, hard])
    front = np.tile(np.arange(len(random)), 3)
    return query, front, back


def check_splits():
    """Reject shared consumer IDs or byte-identical images across partitions."""
    ids, images = {}, {}
    for split in ("train", "val", "test"):
        with (DATA / f"{split}_pairs.csv").open() as stream:
            for row in csv.DictReader(stream):
                if ids.setdefault(row["pilltype_id"], split) != split:
                    raise ValueError("Consumer product overlap")
                for side in ("front_path", "back_path"):
                    key = hashlib.sha256((ROOT / row[side]).read_bytes()).digest()
                    if images.setdefault(key, split) != split:
                        raise ValueError("Consumer photograph overlap")


OUT = ROOT / "evaluation/screening/anomaly"
MODEL = OUT / "selected.json"


def dependencies():
    return {**fingerprint(), VISUAL.name: hashlib.sha256(VISUAL.read_bytes()).hexdigest()}


def reference_evidence(batch):
    ids, gaps, comparisons = batch
    visual, limits = load_head(VISUAL, VISUAL_TASK, fingerprint(), comparisons.shape[-1])
    discrepancy = visual(comparisons[:, 0]).detach().numpy()
    return ids[:, 0], gaps, discrepancy, limits
