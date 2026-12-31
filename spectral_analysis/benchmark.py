"""Twenty prespecified CNN configurations on two separate NIR tasks."""

import json
from itertools import product

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, log_loss

from .models import BASELINES, Model, load_cnn, transform
from .sources import RAW, REPORT, verify

PROFILES = ("raw", "snv", "smooth", "slope", "snv_slope")
RECIPES = ((8, 3), (16, 5), (16, 9), (32, 5))


def datasets():
    brand = pd.read_csv(RAW / "tylenol_topcare_samples.csv").copy()
    mix = pd.read_csv(RAW / "Acetaminophen_mixture_CNN_Binary.csv").copy()
    mystery = pd.read_csv(RAW / "Mystery_testing_data.csv").copy()
    key = pd.read_csv(RAW / "Mystery_labels.csv")
    stress = pd.read_csv(RAW / "ternary_samples.csv").copy()
    bands = brand.columns[:228]
    if not all(bands.equals(d.columns[:228]) for d in [mix, mystery, stress]):
        raise ValueError("Wavelength grids differ")
    if not mystery.label_name.equals(key.label_name):
        raise ValueError("Mismatched mystery sample IDs")
    mystery["label"] = key["Actual "]
    brand["target"] = brand.label_name.str.endswith(" Lactose").astype(int)
    brand["split"] = np.select(
        [brand.label_name.str.contains("TopCare"), brand.label_name.str.contains("Rapid Release")],
        ["test", "validation"],
        default="train",
    )
    mix["split"] = np.where(
        mix.label_name.isin(
            [
                "90 Acetaminophen 10 Lactose",
                "50 Acetaminophen 50 Lactose",
                "10 Acetaminophen 90 Ascorbic Acid",
            ]
        ),
        "validation",
        "train",
    )
    mystery["split"] = "test"
    stress["split"] = "stress"
    mixture = pd.concat([mix, mystery, stress], ignore_index=True).copy()
    mixture["target"] = (mixture.label < 0.9).astype(int)
    for frame in (brand, mixture):
        if (
            frame.duplicated(subset=bands).any()
            or frame.groupby("label_name").split.nunique().max() != 1
        ):
            raise ValueError("Duplicated scan or group across splits")
    return bands, {"brand": brand, "mixture": mixture}


def metrics(y, p):
    tn, fp, fn, tp = map(int, confusion_matrix(y, p, labels=[0, 1]).ravel())
    return dict(
        n=len(y),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        accuracy=(tp + tn) / len(y),
        balanced_accuracy=float(balanced_accuracy_score(y, p)),
        sensitivity=tp / (tp + fn),
        specificity=tn / (tn + fp),
    )


def tune(frame, bands, task):
    train = frame[frame.split == "train"]
    val = frame[frame.split == "validation"]
    x = train[bands].to_numpy()
    y = train.target.to_numpy()
    vx = val[bands].to_numpy()
    vy = val.target.to_numpy()
    rows = []
    best = None
    for i, (profile, (width, kernel)) in enumerate(product(PROFILES, RECIPES), 1):
        model = Model("cnn", profile, width, kernel).fit(x, y)
        z = model.scaler.transform(transform(vx, profile))
        with torch.no_grad():
            prob = (
                model.model(torch.tensor(z, dtype=torch.float32)).softmax(1).numpy().astype(float)
            )
        scores = metrics(vy, prob.argmax(1))
        loss = float(log_loss(vy, prob / prob.sum(1, keepdims=True)))
        rank = (scores["balanced_accuracy"], -loss)
        rows.append(dict(task=task, trial=i, **model.config, **scores, log_loss=loss))
        if best is None or rank > best[0]:
            best = (rank, i, model)
        print(task, i, round(rank[0], 4), flush=True)
    winner = best[2]
    path = REPORT / f"{task}.npz"
    labels = ["unmodified", "lactose_added"] if task == "brand" else ["at_least_90", "below_90"]
    winner.save_cnn(path, bands, labels, task)
    restored, _ = load_cnn(path, bands.astype(float), task)
    np.testing.assert_array_equal(winner.predict(vx), restored.predict(vx))
    models = {"cnn": restored}
    for kind in BASELINES:
        model = Model(kind).fit(x, y)
        rows.append(
            dict(task=task, trial=0, kind=kind, profile="raw", **metrics(vy, model.predict(vx)))
        )
        models[kind] = model
    return best[1], models, rows


def evaluate(frame, bands, models):
    test = frame[frame.split == "test"].copy()
    results = {}
    for kind, model in models.items():
        test[kind] = model.predict(test[bands].to_numpy())
        results[kind] = metrics(test.target, test[kind])
    grouped = test.groupby("label_name")
    counts = grouped.agg(target=("target", "first"), n=("target", "size"), alerts=("cnn", "sum"))
    if "stress" in frame.split.values:
        if not (counts.n == 10).all() or (grouped.target.nunique() != 1).any():
            raise ValueError("Invalid mystery groups")
        results["cnn_sample_vote"] = metrics(counts.target, (counts.alerts >= 5).astype(int))
        extra = frame[frame.split == "stress"]
        if not extra.target.eq(1).all():
            raise ValueError("Expected only challenge mixtures")
        results["ternary"] = {
            "flagged": int(models["cnn"].predict(extra[bands].to_numpy()).sum()),
            "n": len(extra),
        }
    return results, counts


def main():
    torch.set_num_threads(2)
    verify()
    REPORT.mkdir(exist_ok=True)
    bands, tasks = datasets()
    selections = {name: tune(frame, bands, name) for name, frame in tasks.items()}
    report = {}
    rows = []
    for name, (trial, models, history) in selections.items():
        rows.extend(history)
        scores, groups = evaluate(tasks[name], bands, models)
        groups.to_csv(REPORT / f"{name}_groups.csv")
        report[name] = dict(selected_trial=trial, **scores)
        print(name, trial, scores["cnn"])
    pd.DataFrame(rows).to_csv(REPORT / "validation.csv", index=False, float_format="%.8g")
    (REPORT / "held_out.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
