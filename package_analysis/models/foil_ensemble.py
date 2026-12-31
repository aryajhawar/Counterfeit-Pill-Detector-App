"""Confidence calibration and transparent field-level fusion of frozen blister experts."""

import json
from functools import lru_cache

import numpy as np
from scipy.special import expit, logit

from package_analysis.models.foil import predict
from package_analysis.training.foil_ensemble.data import OUT, RECOVERY
from package_analysis.training.foil_recovery.data import PRIOR


@lru_cache(None)
def members():
    return [
        json.loads((folder / file).read_text())
        for folder, file in (
            (PRIOR, "selected.json"),
            (RECOVERY, "selected.json"),
            (OUT, "local.json"),
            (OUT, "combined.json"),
        )
    ]


def member_scores(rows, x):
    return np.column_stack([predict(rows, x, m) for m in members()])


def transform(scores, indices, scale):
    subset = scores[:, indices]
    if scale == "logit":
        return logit(np.clip(subset, 0.005, 0.995))
    if scale == "linear":
        return (subset - 0.5) * 6
    raise ValueError("Unknown calibration scale")


def calibrated(scores, head):
    x = transform(scores, head["indices"], head["scale"])
    return expit(x @ head["weights"] + head["bias"])


def blend(rows, scores, model):
    if scores.shape != (len(rows), 4) or not np.isfinite(scores).all():
        raise ValueError("Invalid ensemble input")
    result = np.full(len(rows), np.nan)
    for k, head in model["heads"].items():
        ix = [j for j, r in enumerate(rows) if r["kind"] == k]
        if ix:
            result[ix] = calibrated(scores[ix], head)
    if not np.isfinite(result).all():
        raise ValueError("Unsupported field")
    return result
