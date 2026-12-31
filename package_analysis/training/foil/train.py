"""Select four field-specific heads together on disjoint blister products."""

import csv
import json
from itertools import product

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

from package_analysis.models.foil import flagged, predict_head
from package_analysis.training.foil.data import GROUPS, OUT, WORK
from package_analysis.training.print_audit.annotations import KINDS

# OCR voting (6), stroke and local matching (27), visual pair (18), raw/normalized CNN (12 each).
PROFILES = {
    "original_cnn": np.r_[:6, 33:63],
    "corrected_cnn": np.r_[:33, 63:75],
    "dual_cnn": np.r_[:33, 51:75],
    "stroke_original": np.r_[:63],
    "all": np.r_[:75],
}


def load(split):
    with (WORK / (split + ".csv")).open() as f:
        rows = list(csv.DictReader(f))
    x = np.load(WORK / (split + ".npy"))
    if x.shape != (len(rows), 75) or not np.isfinite(x).all():
        raise ValueError("Unexpected feature data")
    if any(r["product"] not in GROUPS[split] or r["split"] != split for r in rows):
        raise ValueError("Incorrect data split")
    return rows, x


def export(net, cols):
    p = net.init_.class_prior_
    trees = []
    for est in net.estimators_[:, 0]:
        tree = est.tree_
        values = net.learning_rate * tree.value[:, 0, 0]
        trees.append(
            [
                a.tolist()
                for a in (
                    tree.children_left,
                    tree.children_right,
                    tree.feature,
                    tree.threshold,
                    values,
                )
            ]
        )
    return dict(columns=cols.tolist(), bias=float(np.log(p[1] / p[0])), trees=trees)


def fit(train, valid, kind, profile, depth, weight):
    rows, x = train
    idx = [i for i, r in enumerate(rows) if r["kind"] == kind]
    cols = PROFILES[profile]
    y = np.array([rows[i]["case"].endswith("altered") for i in idx], int)
    w = np.array([weight if rows[i]["case"] == "original" else 1.0 for i in idx])
    w[y == 1] *= w[y == 0].sum() / w[y == 1].sum()
    model = GradientBoostingClassifier(
        n_estimators=72,
        learning_rate=0.075,
        max_depth=depth,
        min_samples_leaf=5,
        max_features=0.65,
        subsample=0.87,
        random_state=628,
    )
    model.fit(x[idx][:, cols], y, sample_weight=w)
    head = export(model, cols)
    rows, x = valid
    idx = [i for i, r in enumerate(rows) if r["kind"] == kind]
    s = predict_head(x[idx], head)
    np.testing.assert_allclose(s, model.predict_proba(x[idx][:, cols])[:, 1], atol=1e-7)
    head["threshold"] = calibrate([rows[i]["case"] for i in idx], s)
    return head, idx, s


def calibrate(cases, scores):
    """Minimize control/untouched false alarms while retaining both types of edits."""
    groups = {k: np.sort(scores[np.array(cases) == k]) for k in set(cases)}
    if not {"altered", "original", "control"} <= groups.keys():
        raise ValueError("Incomplete calibration")
    candidates = np.arange(1, 100) / 100
    rates = {
        k: 1 - np.searchsorted(v, candidates, side="right") / len(v) for k, v in groups.items()
    }
    base = rates["altered"] - rates["control"]
    camera = rates.get("camera_altered", rates["altered"]) - rates.get(
        "camera_control", rates["control"]
    )
    objective = (
        0.75 * base + 0.25 * camera - 0.65 * rates["original"] - 0.015 * np.abs(candidates - 0.5)
    )
    return float(candidates[np.argmax(objective)])


def summarize(rows, scores, model):
    output = {}
    seen = set()
    alarms = set()
    for r, s in zip(rows, scores, strict=True):
        field = output.setdefault(r["kind"], {})
        bucket = field.setdefault(r["case"], dict(n=0, flagged=0))
        bucket["n"] += 1
        alert = flagged(r, s, model)
        bucket["flagged"] += int(alert)
        if r["case"] == "original":
            seen.add(r["uid"])
            if alert:
                alarms.add(r["uid"])

    def metric(prefix):
        def count(case):
            entries = [f[prefix + case] for f in output.values() if prefix + case in f]
            return sum(v["flagged"] for v in entries), sum(v["n"] for v in entries)

        tp, n = count("altered")
        fp, m = count("control")
        if not n or n != m:
            raise ValueError("Missing paired controls")
        return dict(
            pairs=n,
            detected=tp,
            false_alarms=fp,
            sensitivity=tp / n,
            false_alarm_rate=fp / n,
            balanced=(tp + n - fp) / (2 * n),
        )

    return dict(
        fields=output,
        standard=metric(""),
        camera=metric("camera_"),
        original_scored=len(seen),
        original_flagged=len(alarms),
    )


def select(train, valid):
    runs = []
    best = None
    configs = product(PROFILES, (2, 4), (1.0, 3.0))
    for i, (profile, depth, weight) in enumerate(configs, 1):
        model = dict(iteration=i, profile=profile, depth=depth, original_weight=weight, heads={})
        scores = np.empty(len(valid[0]))
        for k in KINDS:
            head, idx, s = fit(train, valid, k, profile, depth, weight)
            scores[idx] = s
            model["heads"][k] = head
        stats = summarize(valid[0], scores, model)
        fpr = stats["original_flagged"] / stats["original_scored"]
        standard = stats["standard"]["balanced"]
        camera = stats["camera"]["balanced"]
        key = 0.8 * standard + 0.2 * camera - 0.3 * fpr
        runs.append(
            dict(
                iteration=i,
                profile=profile,
                depth=depth,
                original_weight=weight,
                thresholds={k: v["threshold"] for k, v in model["heads"].items()},
                objective=key,
                **stats,
            )
        )
        print(i, *[round(v, 4) for v in (standard, camera, fpr, key)], flush=True)
        if best is None or key > best:
            best, chosen = key, model
    return runs, chosen


def main():
    runs, chosen = select(load("train"), load("val"))
    (OUT / "validation.json").write_text(json.dumps(runs, indent=2, allow_nan=False) + "\n")
    (OUT / "selected.json").write_text(json.dumps(chosen, allow_nan=False) + "\n")
    print("Selected", chosen["iteration"])


if __name__ == "__main__":
    main()
