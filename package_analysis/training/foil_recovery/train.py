"""Fit on the original training products and select one of 20 configurations on validation."""

import json
from itertools import product

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

from package_analysis.models.foil import predict_head
from package_analysis.models.print_regions import discrepancy
from package_analysis.training.foil.train import export, load, summarize
from package_analysis.training.foil_recovery.data import OUT, WORK
from package_analysis.training.print_audit.annotations import KINDS

# Frozen 75 baseline features, 39 flow values, 66 absolute ink descriptors,
# 66 changes from the reference, and six independent OCR measurements.
PROFILES = {
    "flow": np.r_[:114, 246:252],
    "flow_delta": np.r_[:114, 180:252],
    "flow_ink": np.r_[:114, 114:180, 246:252],
    "local": np.r_[:6, 51:252],
    "all": np.r_[:252],
}


def enrich(rows, base, motion, ocr):
    votes = iter(ocr)
    numeric = np.zeros((len(rows), 6), np.float32)
    for i, r in enumerate(rows):
        if r["kind"] != "dosage":
            continue
        text, support, margin, count = next(votes)
        r.update(recovered=text, support=support, margin=margin, votes=count)
        diff = discrepancy(text, r["expected"])
        numeric[i] = [
            support if diff is True else 0,
            support if diff is False else 0,
            margin if diff is True else 0,
            margin if diff is False else 0,
            count / 10,
            float(text == r["read"] and bool(text)),
        ]
    if next(votes, None) is not None:
        raise ValueError("Extra numeric predictions")
    x = np.column_stack([base, motion, numeric])
    if x.shape != (len(rows), 252) or not np.isfinite(x).all():
        raise ValueError("Invalid comparison features")
    return rows, x


def dataset(split):
    rows, base = load(split)
    return enrich(
        rows,
        base,
        np.load(WORK / (split + ".npy")),
        json.loads((WORK / (split + "_ocr.json")).read_text()),
    )


def cutoff(rows, p):
    tags = np.asarray([r["case"] for r in rows])
    candidates = np.arange(1, 100) / 100
    rates = {tag: np.mean(p[tags == tag, None] > candidates, axis=0) for tag in set(tags)}
    base = rates["altered"] - rates["control"]
    stress = rates.get("camera_altered", rates["altered"]) - rates.get(
        "camera_control", rates["control"]
    )
    utility = (
        0.75 * base + 0.25 * stress - 0.55 * rates["original"] - 0.02 * np.abs(candidates - 0.5)
    )
    return float(candidates[utility.argmax()])


def subset(data, kind, columns):
    rows, x = data
    idx = [j for j, r in enumerate(rows) if r["kind"] == kind]
    return idx, [rows[j] for j in idx], x[idx][:, columns]


def trial(train, val, iteration, name, depth, weight):
    columns = PROFILES[name]
    spec = dict(iteration=iteration, profile=name, depth=depth, original_weight=weight, heads={})
    scores = np.zeros(len(val[0]), float)
    for kind in KINDS:
        _, rows, x = subset(train, kind, columns)
        y = np.array([r["case"].endswith("altered") for r in rows], int)
        w = np.array([weight if r["case"] == "original" else 1.0 for r in rows])
        w[y == 1] *= w[y == 0].sum() / w[y == 1].sum()
        clf = GradientBoostingClassifier(
            n_estimators=88,
            learning_rate=0.072,
            max_depth=depth,
            min_samples_leaf=5,
            max_features=0.35,
            subsample=0.9,
            random_state=126,
        )
        clf.fit(x, y, sample_weight=w)
        head = export(clf, columns)
        idx, fields, vx = subset(val, kind, columns)
        pred = predict_head(val[1][idx], head)
        np.testing.assert_allclose(pred, clf.predict_proba(vx)[:, 1], atol=1e-7)
        head["threshold"] = cutoff(fields, pred)
        spec["heads"][kind] = head
        scores[idx] = pred
    metrics = summarize(val[0], scores, spec)
    regular = metrics["standard"]["balanced"]
    stress = metrics["camera"]["balanced"]
    alarm = metrics["original_flagged"] / metrics["original_scored"]
    objective = 0.8 * regular + 0.2 * stress - 0.26 * alarm
    result = dict(
        iteration=iteration,
        profile=name,
        depth=depth,
        original_weight=weight,
        thresholds={k: v["threshold"] for k, v in spec["heads"].items()},
        objective=objective,
        **metrics,
    )
    print(
        iteration,
        name,
        round(regular, 4),
        round(stress, 4),
        round(alarm, 4),
        round(objective, 4),
        flush=True,
    )
    return spec, result


def main():
    train = dataset("train")
    validation = dataset("val")
    history = []
    best = -np.inf
    for i, params in enumerate(product(PROFILES, (2, 4), (1.0, 3.0)), 1):
        model, metrics = trial(train, validation, i, *params)
        history.append(metrics)
        if metrics["objective"] > best:
            selected = model
            best = metrics["objective"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "validation.json").write_text(json.dumps(history, indent=2, allow_nan=False) + "\n")
    (OUT / "selected.json").write_text(json.dumps(selected, allow_nan=False) + "\n")
    print("Selected", selected["iteration"])


if __name__ == "__main__":
    main()
