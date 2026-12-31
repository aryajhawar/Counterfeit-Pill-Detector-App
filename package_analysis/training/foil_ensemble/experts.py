"""Train two complementary specialists on training products, never on calibration products."""

import json

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

from package_analysis.models.foil import predict_head
from package_analysis.training.foil.train import export
from package_analysis.training.foil_ensemble.data import OUT, WORK
from package_analysis.training.foil_recovery.train import dataset
from package_analysis.training.print_audit.annotations import KINDS


def samples(split):
    if split == "alternate":
        rows = json.loads((WORK / "alternate.json").read_text())
        base = np.load(WORK / "alternate_base.npy")
    else:
        rows, base = dataset(split)
    delta = np.load(WORK / (split + "_detail.npy"))
    x = np.column_stack([base, delta])
    if x.shape != (len(rows), 535) or not np.isfinite(x).all():
        raise ValueError("Inconsistent features")
    return rows, x


def fit_expert(rows, x, local):
    heads = {}
    for kind in KINDS:
        idx = [i for i, r in enumerate(rows) if r["kind"] == kind]
        y = np.array([int(rows[i]["case"].endswith("altered")) for i in idx])
        w = np.array([2.0 if rows[i]["case"] == "original" else 1.0 for i in idx])
        w[y == 1] *= w[y == 0].sum() / w[y == 1].sum()
        # Keep both OCR passes for numeric comparisons even on the local-only branch.
        cols = np.r_[:6, 246:535] if local else np.arange(x.shape[1])
        values = x[idx][:, cols]
        estimator = GradientBoostingClassifier(
            n_estimators=96,
            learning_rate=0.075,
            max_depth=3 if local else 4,
            subsample=0.85,
            max_features="sqrt",
            min_samples_leaf=4,
            random_state=319 if local else 711,
        )
        estimator.fit(values, y, sample_weight=w)
        head = export(estimator, cols)
        np.testing.assert_allclose(
            predict_head(x[idx], head), estimator.predict_proba(values)[:, 1], atol=1e-7
        )
        heads[kind] = head
        print("local" if local else "combined", kind, len(idx), flush=True)
    return dict(heads=heads)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train = samples("train")
    for name in ("local", "combined"):
        model = fit_expert(*train, name == "local")
        (OUT / (name + ".json")).write_text(json.dumps(model, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
