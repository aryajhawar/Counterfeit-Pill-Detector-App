"""Fit a binary research classifier using independently verified physical pills."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from pill_recognition.models.authenticity import (
    AUTH_TASK, VISUAL_TASK, authenticity_decision, authenticity_features, fit_head,
    load_head, visual_decision,
)
from pill_recognition.training.pill_photos import prepare_pair
from pill_recognition.training.screen_features import AUTH, VISUAL, fingerprint, unlabeled

COLUMNS = ("sample_id", "group_id", "product_id", "front_path", "back_path",
           "label", "verification_source", "verification_id", "split")
LABELS = {"genuine": 0, "counterfeit": 1}
SPLITS = ("train", "val", "test")


def read_manifest(path):
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = set(COLUMNS) - set(rows.columns)
    if missing or rows.empty:
        raise ValueError(f"Need verified sample records. Missing columns {sorted(missing)}")
    for col in COLUMNS:
        rows[col] = rows[col].str.strip()
        if rows[col].str.lower().isin(["", "unknown", "unverified", "none", "n/a", "nan"]).any():
            raise ValueError(f"Missing or unknown {col}")
    if rows.verification_source.str.contains(r"e[ _-]?pill[ _-]?id", case=False).any():
        raise ValueError("ePillID alone cannot verify authenticity")
    if rows.sample_id.duplicated().any():
        raise ValueError("One front/back pair per unique sample_id is required")
    if set(rows.split) != set(SPLITS):
        raise ValueError("Use train, val and test splits")
    for split in SPLITS:
        if set(rows.loc[rows.split == split, "label"]) != set(LABELS):
            raise ValueError(f"{split} must include verified genuine and counterfeit samples only")
    for keys in [["group_id"], ["verification_source", "verification_id"]]:
        if (rows.groupby(keys).split.nunique() > 1).any():
            raise ValueError(f"Split leakage across {keys}")
    return rows


def extract_pairs(rows, base, workers):
    with TemporaryDirectory() as folder:
        seen = set()
        pairs = [prepare_pair(base/r.front_path, base/r.back_path, folder, seen)
                 for r in rows.itertuples()]
        # V12 only sees the two photographs, never IDs, labels or verification data.
        return unlabeled(pairs, workers)


def choose_threshold(y, scores):
    fpr, tpr, thresholds = roc_curve(y, scores, drop_intermediate=False)
    quality = tpr - fpr
    if quality.max() <= 0:
        raise ValueError("No useful separation on validation. Refusing to export a classifier")
    # Maximize balanced accuracy, preferring higher sensitivity on ties.
    return float(thresholds[np.flatnonzero(np.isclose(quality, quality.max()))[-1]])


def evaluate(y, scores, threshold, status):
    tn, fp, fn, tp = map(int, confusion_matrix(y, scores >= threshold, labels=[0, 1]).ravel())
    decisions = np.array([authenticity_decision(s, v, threshold) for s, v in zip(status, scores)])
    gated = {label: {d: int(((y == i) & (decisions == d)).sum()) for d in (*LABELS, "undetermined")}
             for label, i in LABELS.items()}
    return dict(n=len(y), raw_classifier=dict(accuracy=(tp+tn)/len(y), sensitivity=tp/(tp+fn),
                specificity=tn/(tn+fp), auc=float(roc_auc_score(y, scores)), tn=tn, fp=fp, fn=fn, tp=tp),
                coverage=float(np.mean(decisions != "undetermined")), decisions_by_true_label=gated)


def train(manifest, output, workers):
    rows = read_manifest(manifest)
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    depends = fingerprint()
    ids, gaps, comparisons = extract_pairs(rows, manifest.parent, workers)
    visual, limits = load_head(VISUAL, VISUAL_TASK, depends, comparisons.shape[-1])
    x = authenticity_features(comparisons, gaps)
    y = rows.label.map(LABELS).to_numpy()
    train_idx, val, test = [(rows.split == s).to_numpy(copy=True) for s in SPLITS]
    model = fit_head(x[train_idx], torch.tensor(y[train_idx]))
    with torch.no_grad():
        scores = model(x).numpy()
        discrepancy = visual(comparisons[:, 0]).numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite scores")
    status = np.array([visual_decision(i, g, d, limits)[0]
                       for i, g, d in zip(ids[:, 0], gaps, discrepancy)])
    threshold = choose_threshold(y[val], scores[val])
    summary = dict(task=AUTH_TASK, manifest_sha256=digest, threshold=threshold,
                   counts=pd.crosstab(rows.label, rows.split).to_dict(),
                   validation=evaluate(y[val], scores[val], threshold, status[val]),
                   test=evaluate(y[test], scores[test], threshold, status[test]))
    report = json.dumps(summary, indent=2, allow_nan=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(task=AUTH_TASK, state=model.state_dict(), threshold=threshold,
                    manifest_sha256=digest,
                    depends={**depends, VISUAL.name: hashlib.sha256(VISUAL.read_bytes()).hexdigest()}), output)
    output.with_suffix(".json").write_text(report + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=AUTH)
    args = parser.parse_args()
    if args.workers < 1 or args.output.suffix != ".pth" or args.output.resolve() == VISUAL.resolve():
        parser.error("Use a positive worker count and a separate .pth output")
    try:
        print(train(args.manifest, args.output, args.workers))
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
