"""Product-grouped confidence stacking and selection on the blister validation partition."""

import json
from itertools import product

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from package_analysis.models.foil_consensus import attach, resolve
from package_analysis.models.foil_ensemble import calibrated, member_scores, transform
from package_analysis.training.foil.train import summarize
from package_analysis.training.foil_ensemble.data import OUT, WORK
from package_analysis.training.foil_ensemble.experts import samples
from package_analysis.training.foil_recovery.data import REGIONS, records
from package_analysis.training.print_audit.annotations import KINDS

MIXES = ((0, 1), (0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 1, 2, 3))


def read_data(split):
    rows, x = samples(split)
    ink = json.loads((WORK / (split + "_ocr.json")).read_text())
    vision = json.loads((WORK / (split + "_vision.json")).read_text())
    attach(rows, ink, vision)
    return rows, member_scores(rows, x)


def target(rows):
    return np.array([int(r["case"].endswith("altered")) for r in rows])


def calibrate(rows, scores, indices, scale):
    """Nonnegative weights ensure stronger alarms cannot reduce the fused score."""
    x = transform(scores, indices, scale)
    y = target(rows)
    if len(set(y)) != 2:
        raise ValueError("Both outcomes are required for calibration")

    def loss(params):
        w = params[:-1]
        z = x @ w + params[-1]
        residual = expit(z) - y
        return (
            np.sum(np.logaddexp(0, z) - y * z) + 0.5 * w @ w,
            np.r_[x.T @ residual + w, residual.sum()],
        )

    res = minimize(
        loss,
        np.zeros(x.shape[1] + 1),
        jac=True,
        bounds=[(0, None)] * x.shape[1] + [(None, None)],
        method="L-BFGS-B",
    )
    if not res.success:
        raise ValueError(res.message)
    return dict(
        weights=res.x[:-1].tolist(), bias=float(res.x[-1]), indices=list(indices), scale=scale
    )


def threshold(rows, scores, cost):
    levels = np.arange(50, 100) / 100
    tags = np.array([r["case"] for r in rows])
    rates = {k: (scores[tags == k, None] > levels).mean(0) for k in set(tags)}
    standard = rates["altered"] - rates["control"]
    camera = rates.get("camera_altered", rates["altered"]) - rates.get(
        "camera_control", rates["control"]
    )
    utility = (
        0.75 * standard + 0.25 * camera - cost * rates["original"] - 0.03 * np.abs(levels - 0.70)
    )
    return float(levels[utility.argmax()])


def diagnostics(rows, p):
    y = target(rows)
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(abs((p[bins == j] - y[bins == j]).sum()) for j in range(10)) / len(y)
    return dict(brier=float(np.mean((p - y) ** 2)), ece=float(ece))


def fit(rows, scores, indices, scale, cost):
    heads = {}
    types = np.array([r["kind"] for r in rows])
    for kind in KINDS:
        idx = np.flatnonzero(types == kind)
        data = [rows[i] for i in idx]
        head = calibrate(data, scores[idx], indices, scale)
        head["threshold"] = threshold(data, calibrated(scores[idx], head), cost)
        heads[kind] = head
    return dict(heads=heads)


def out_of_fold(rows, scores, indices, scale, cost):
    # Only fit a field when there are data to score on the left-out product.
    values = np.full(len(rows), np.nan)
    cutoffs = np.full(len(rows), np.nan)
    groups = np.array([r["product"] for r in rows])
    fields = np.array([r["kind"] for r in rows])
    for kind in KINDS:
        for group in sorted(set(groups[fields == kind])):
            idx = np.flatnonzero((groups != group) & (fields == kind))
            held = (groups == group) & (fields == kind)
            train = [rows[i] for i in idx]
            head = calibrate(train, scores[idx], indices, scale)
            cutoffs[held] = threshold(train, calibrated(scores[idx], head), cost)
            values[held] = calibrated(scores[held], head)
    if not np.isfinite(values + cutoffs).all():
        raise ValueError("Incomplete validation folds")
    return values, cutoffs


def trial(rows, scores, index, config):
    indices, scale, cost = config
    p, cutoffs = out_of_fold(rows, scores, indices, scale, cost)
    # Use a zero cutoff on margins since each held-out product has its own calibration.
    stats = summarize(rows, p - cutoffs, dict(heads={k: dict(threshold=0) for k in KINDS}))
    stats.update(diagnostics(rows, p))
    flags = set()
    specs = json.loads(REGIONS.read_text())
    seen = {}
    for row, alert in zip(rows, p > cutoffs, strict=True):
        if row["case"] != "original":
            continue
        uid = row["uid"]
        if alert:
            flags.add(uid)
        if row["kind"] == "dosage":
            value, stable, _ = resolve(row)
            if not stable or value != row["expected"]:
                continue
        seen.setdefault(uid, set()).add(row["kind"])
    attempts = [r for r in records() if r["split"] == "val"]
    deferred = sum(
        r["uid"] not in flags and seen.get(r["uid"], set()) != set(specs[r["product"]]["regions"])
        for r in attempts
    )
    stats.update(inconclusive=deferred, photos=len(attempts))
    if stats["original_flagged"] != len(flags):
        raise ValueError("Incorrect photo aggregation")
    objective = (
        0.80 * stats["standard"]["balanced"]
        + 0.20 * stats["camera"]["balanced"]
        - 0.35 * len(flags) / stats["original_scored"]
        - 0.12 * deferred / len(attempts)
        - 0.12 * stats["brier"]
    )
    return dict(
        iteration=index, indices=list(indices), scale=scale, cost=cost, objective=objective, **stats
    )


def main():
    rows, scores = read_data("val")
    runs = []
    configs = list(product(MIXES, ("linear", "logit"), (0.75, 1.5)))
    for index, config in enumerate(configs, 1):
        r = trial(rows, scores, index, config)
        runs.append(r)
        print(
            index,
            round(r["standard"]["balanced"], 4),
            r["original_flagged"],
            r["inconclusive"],
            round(r["objective"], 4),
            flush=True,
        )
    winner = max(runs, key=lambda r: r["objective"])
    chosen = fit(rows, scores, *configs[winner["iteration"] - 1])
    chosen.update(iteration=winner["iteration"], cost=winner["cost"])
    for name, value in (("validation", runs), ("selected", chosen)):
        (OUT / (name + ".json")).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    print("Selected", chosen["iteration"])


if __name__ == "__main__":
    main()
