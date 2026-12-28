"""Exploratory transfer across publications. Never export a verified classifier."""
import csv
import json
import hashlib
from collections import Counter

import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from pill_recognition.models.authenticity import authenticity_features, fit_head
from pill_recognition.scripts.prepare_published_pills import OUTPUT, ROOT
from pill_recognition.training.screen_features import fingerprint, unlabeled

REPORT = ROOT / "evaluation/screening/published_pills"


def split(rows):
    """Keep both views together and withhold all government photographs."""
    train = np.array([r["source"] == "study" for r in rows])
    y = np.array([int(r["published_label"] == "counterfeit") for r in rows])
    sources = set()
    for group, idx, allowed in [("study", train, {"study"}), ("agency", ~train, {"dea", "fda"})]:
        subset = [r for r, keep in zip(rows, idx) if keep]
        labels = {"counterfeit", "presumed_authentic" if group == "study" else "agency_authentic"}
        if {r["published_label"] for r in subset} != labels or {r["source"] for r in subset} != allowed:
            raise ValueError(f"Unexpected {group} labels or sources")
        files = {r[k] for r in subset for k in ("original_a", "original_b")}
        if files & sources:
            raise ValueError("Source leakage")
        sources.update(files)
    return train, y


def benchmark(rows, x):
    train, y = split(rows)
    if len(rows) != len(x) or not torch.isfinite(x).all():
        raise ValueError("Missing or invalid features")
    head = fit_head(x[train], torch.tensor(y[train]))
    # Fixed logit cutoff. No validation or tuning against agency labels.
    with torch.no_grad():
        scores = head(x[~train]).numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite model output")
    predicted = scores >= 0
    truth = y[~train]
    tn, fp, fn, tp = map(int, confusion_matrix(truth, predicted, labels=[0, 1]).ravel())
    detail = []
    for r, prediction in zip((r for r, t in zip(rows, train) if not t), predicted):
        detail.append(dict(example=r["example"], source=r["source"], product=r["product"],
                           published_label=r["published_label"],
                           model_class="counterfeit" if prediction else "comparison",
                           agrees=bool(prediction == (r["published_label"] == "counterfeit"))))
    return dict(task="published_example_agreement", verified_accuracy=None,
                limitation="Presumed controls and agency examples without specimen IDs. No authentication use.",
                training_counts=dict(Counter(r["published_label"] for r, t in zip(rows, train) if t)),
                fixed_logit_threshold=0, held_out=dict(n=len(truth), correct=tp+tn, agreement=(tp+tn)/len(truth),
                tn=tn, fp=fp, fn=fn, tp=tp, examples=detail))


def main():
    with (OUTPUT / "examples.csv").open() as f:
        rows = list(csv.DictReader(f))
    split(rows)
    pairs = [(OUTPUT / r["view_a"], OUTPUT / r["view_b"]) for r in rows]
    if len({hashlib.sha256(p.read_bytes()).digest() for pair in pairs for p in pair}) != 2*len(rows):
        raise ValueError("Repeated photograph")
    _, gaps, candidates = unlabeled(pairs, workers=4)
    result = benchmark(rows, authenticity_features(candidates, gaps))
    result["depends"] = fingerprint()
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "pilot.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps(result["held_out"], indent=2))


if __name__ == "__main__":
    main()
