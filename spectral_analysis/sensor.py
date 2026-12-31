"""AS7265x field-kit ingestion and one prediction per physical tablet."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix

from .models import BASELINES, Model, load_cnn
from .sources import ROOT

NM = [410, 435, 460, 485, 510, 535, 560, 585, 610, 645, 680, 705, 730, 760, 810, 860, 900, 940]
BANDS = [f"nm_{w}" for w in NM]
SETTINGS = [
    "sensor_id",
    "firmware",
    "gain",
    "integration_ms",
    "illumination",
    "distance_mm",
    "units",
]
DOMAIN = "AS7265x-reflectance"


def require(frame, fields):
    for field in fields:
        if field not in frame or frame[field].isna().any() or frame[field].eq("").any():
            raise ValueError(f"Missing {field}")


def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).apply(lambda col: col.str.strip())


def calibrate(readings, min_span, saturation, max_sd):
    if readings.empty:
        raise ValueError(
            "No sensor readings yet. Collect five scans and both references per tablet."
        )
    if (
        not np.isfinite([min_span, saturation, max_sd]).all()
        or not 0 < min_span < saturation
        or max_sd <= 0
    ):
        raise ValueError("Invalid QC limits")
    require(readings, ["reading_id", "reading_type", "session_id", "qc", *SETTINGS, *BANDS])
    if (
        not readings.reading_type.isin(["dark", "white", "sample"]).all()
        or not readings.qc.str.lower().eq("pass").all()
    ):
        raise ValueError("Unknown reading type or failed QC")
    if readings.reading_id.duplicated().any():
        raise ValueError("Duplicate reading ID")
    rows = readings.set_index("reading_id")
    values = rows[BANDS].astype(float)
    if (
        not np.isfinite(values).all().all()
        or (values < 0).any().any()
        or (values >= saturation).any().any()
    ):
        raise ValueError("Invalid or saturated reading")
    scans = rows[rows.reading_type == "sample"]
    if scans.empty or rows.loc[rows.reading_type != "sample", "sample_id"].ne("").any():
        raise ValueError("Expected sample rows and references with blank sample IDs")
    require(scans, ["sample_id", "scan_index", "dark_id", "white_id"])
    if len(scans[SETTINGS].drop_duplicates()) != 1:
        raise ValueError("Use a single sensor configuration per experiment")
    results = []
    for sample_id, group in scans.groupby("sample_id"):
        if len(group) != 5 or set(group.scan_index) != set("12345"):
            raise ValueError(f"{sample_id} needs exactly five scans numbered 1 through 5")
        ratios = []
        for rid, scan in group.iterrows():
            for kind, ref in [("dark", scan.dark_id), ("white", scan.white_id)]:
                if (
                    ref not in rows.index
                    or rows.at[ref, "reading_type"] != kind
                    or any(rows.at[ref, k] != scan[k] for k in ["session_id", *SETTINGS])
                ):
                    raise ValueError(f"{rid} has mismatched {kind} reference")
            dark = values.loc[scan.dark_id]
            span = values.loc[scan.white_id] - dark
            if (span < min_span).any():
                raise ValueError(f"{rid} has weak reference")
            ratio = (values.loc[rid] - dark) / span
            if (ratio < 0).any() or not np.isfinite(ratio).all():
                raise ValueError(f"{rid} has invalid reflectance")
            ratios.append(ratio)
        mean = np.mean(ratios, axis=0)
        sd = np.std(ratios, axis=0, ddof=1)
        if sd.max() > max_sd or mean.std() < 1e-10:
            raise ValueError(f"{sample_id} is unstable or flat")
        results.append([sample_id, *mean, *sd])
    return pd.DataFrame(results, columns=["sample_id", *BANDS, *[f"sd_{w}" for w in NM]])


def join_specimens(features, meta):
    require(meta, ["sample_id", "product_id", "package_id", "lot_id", "group_id", "split"])
    if meta.sample_id.duplicated().any() or set(meta.sample_id) != set(features.sample_id):
        raise ValueError("Expected one metadata row per measured tablet")
    if set(meta.split) != {"train", "validation", "test"} or meta.product_id.nunique() < 2:
        raise ValueError("Require three splits and at least two products")
    for key in ["package_id", "group_id", ["product_id", "lot_id"]]:
        if meta.groupby(key).split.nunique().max() > 1:
            raise ValueError(f"{key} crosses splits")
    if meta.groupby("product_id").split.nunique().min() != 3:
        raise ValueError("Represent each product in all three splits")
    return features.merge(meta, on="sample_id", validate="one_to_one")


def distances(x, centers, scale):
    return np.sqrt(np.mean(((x[:, None, :] - centers) / scale) ** 2, axis=2))


def split_digest(df):
    """Bind the calibration and evaluation sets to the exact field-kit split."""
    fields = ["sample_id", "product_id", "package_id", "lot_id", "group_id", "split"]
    groups = df[fields].sort_values("sample_id").to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(groups.encode()).hexdigest()


def train(df, out):
    labels = sorted(df.product_id.unique())

    def split(key):
        data = df[df.split == key]
        return data[BANDS].to_numpy(), np.array([labels.index(v) for v in data.product_id])

    x, y = split("train")
    vx, vy = split("validation")
    tx, ty = split("test")
    models = {kind: Model(kind).fit(x, y) for kind in ("cnn", *BASELINES)}
    validation = {k: float(balanced_accuracy_score(vy, m.predict(vx))) for k, m in models.items()}
    selected = max(validation, key=validation.get)
    centers = np.array([x[y == i].mean(0) for i in range(len(labels))])
    scale = models["cnn"].scaler.scale_
    matched = distances(vx, centers, scale)[np.arange(len(vy)), vy]
    threshold = float(np.quantile(matched, 0.95, method="higher"))
    models["cnn"].save_cnn(out / "sensor.npz", NM, labels, DOMAIN)
    ref = dict(
        centers=centers.tolist(),
        scale=scale.tolist(),
        threshold=threshold,
        validation_median=float(np.median(matched)),
        validation_n=len(matched),
        split_sha256=split_digest(df),
        model_sha256=hashlib.sha256((out / "sensor.npz").read_bytes()).hexdigest(),
        settings=df.iloc[0][SETTINGS].to_dict(),
        labels=labels,
    )
    (out / "reference.json").write_text(json.dumps(ref, indent=2) + "\n")
    results = {}
    for name, model in models.items():
        pred = model.predict(tx)
        results[name] = dict(
            accuracy=float(accuracy_score(ty, pred)),
            balanced_accuracy=float(balanced_accuracy_score(ty, pred)),
            confusion=confusion_matrix(ty, pred).tolist(),
        )
    disagreement = models["cnn"].predict(tx)[:, None] != np.arange(len(labels))
    alert = (distances(tx, centers, scale) > threshold) | disagreement
    correct = np.arange(len(labels)) == ty[:, None]
    report = dict(
        labels=labels,
        validation_balanced_accuracy=validation,
        validation_winner=selected,
        test=results,
        matched_alerts=int(alert[correct].sum()),
        matched_n=len(ty),
        simulated_swap_alerts=int(alert[~correct].sum()),
        simulated_swap_n=int((~correct).sum()),
    )
    (out / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def predictions(features, settings, out, claim):
    """Yield the same measurements for standalone and multimodal screening."""
    model, labels = load_cnn(out / "sensor.npz", NM, DOMAIN)
    ref = json.loads((out / "reference.json").read_text())
    if (
        "model_sha256" in ref
        and hashlib.sha256((out / "sensor.npz").read_bytes()).hexdigest() != ref["model_sha256"]
    ):
        raise ValueError("Sensor model and references do not match")
    if settings != ref["settings"] or labels != ref["labels"] or claim not in labels:
        raise ValueError("Unknown product, sensor settings or incompatible reference")
    x = features[BANDS].to_numpy()
    scores = distances(x, np.array(ref["centers"]), np.array(ref["scale"]))[:, labels.index(claim)]
    for sid, pred, score in zip(features.sample_id, model.predict(x), scores):
        yield dict(
            sample_id=sid,
            cnn_product=labels[pred],
            claim=claim,
            distance=float(score),
            threshold=ref["threshold"],
            validation_median=ref.get("validation_median"),
            review=bool(score > ref["threshold"] or labels[pred] != claim),
        )


def screen(features, settings, out, claim):
    for row in predictions(features, settings, out, claim):
        print(json.dumps(row, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed/sensor")
    parser.add_argument("--min-span", type=float, required=True)
    parser.add_argument("--saturation", type=float, required=True)
    parser.add_argument("--max-sd", type=float, required=True)
    parser.add_argument(
        "--claim", help="Use saved CNN and compare this product ID for every input tablet"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    readings = read_csv(args.kit / "spectral_readings.csv")
    features = calibrate(readings, args.min_span, args.saturation, args.max_sd)
    settings = readings[readings.reading_type == "sample"].iloc[0][SETTINGS].to_dict()
    if args.claim:
        screen(features, settings, args.out, args.claim)
        return
    df = join_specimens(features, read_csv(args.kit / "specimens.csv"))
    for k, v in settings.items():
        df[k] = v
    args.out.mkdir(parents=True, exist_ok=True)
    features.to_csv(args.out / "tablets.csv", index=False)
    train(df, args.out)


if __name__ == "__main__":
    main()
