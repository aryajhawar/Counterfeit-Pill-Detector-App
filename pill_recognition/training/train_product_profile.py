"""Twenty product-specific reference verifiers selected only on catalog validation."""

import json
from itertools import product

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from pill_recognition.models import product_profile as pp
from pill_recognition.models.imprint_anomaly import WIDTH
from pill_recognition.models.imprint_screen import predict
from pill_recognition.scripts.prepare_mixed_view import write_rows
from pill_recognition.scripts.screen_imprint import load_model
from pill_recognition.training.anomaly_data import check_splits
from pill_recognition.training.imprint_data import (
    MODEL as IMPRINT,
)
from pill_recognition.training.imprint_data import (
    digest,
    evaluation,
    gallery_data,
    setup,
    training,
)
from pill_recognition.training.product_data import MODEL, OUT, claimed_features
from pill_recognition.training.train_anomaly import performance, save_json

MODES = ("automatic", "supplied", "single")


def fit_data(profiles):
    ids, x, correct = training(4)
    valid = ids[:, :WIDTH] // 2 != correct[:, None] // 2
    positive = x[np.arange(len(x)), WIDTH + correct % 2]
    negative = x[:, :WIDTH][valid]
    indices = np.concatenate([correct, ids[:, :WIDTH][valid]])
    matrix = pp.features(np.concatenate([positive, negative]), profiles[indices])
    return matrix, np.arange(len(matrix)) < len(positive)


def fit(matrix, truth, c, conflict):
    mean = matrix.mean(0)
    std = matrix.std(0).clip(0.001)
    z = np.clip((matrix - mean) / std, -6, 6)
    model = LogisticRegression(C=c, class_weight="balanced", max_iter=800)
    model.fit(z, truth)
    if model.n_iter_[0] >= 800:
        raise RuntimeError("Failed to converge")
    return dict(
        C=c,
        conflict=conflict,
        mean=mean.tolist(),
        std=std.tolist(),
        coef=model.coef_[0].tolist(),
        intercept=float(model.intercept_[0]),
    )


def inputs(split, bank, profiles, imprint):
    data = evaluation(split, 4)
    _, base_flags, base_scores = predict(data, imprint)
    rivals = pp.features(data.alt, profiles[data.ids])
    keys = np.array([r["identified"] for r in data.rows])
    ids = np.searchsorted(bank.ids, keys)
    if (ids >= len(bank.ids)).any() or not np.array_equal(bank.ids[ids], keys):
        raise ValueError("Missing predicted product")

    def attach(x, ids):
        return pp.features(x, profiles[2 * ids[:, None] + np.arange(2)][:, None])

    batch = dict(
        automatic=attach(data.chosen, ids),
        rivals=rivals,
        prior=base_scores,
        previous=base_flags,
        rows=data.rows,
    )
    if split != "published":
        chosen, claims = claimed_features(split, data, bank)
        batch["supplied"] = attach(chosen, claims)
    return batch


def scores(batch, model):
    rivals = pp.support(batch["rivals"], model).max(-1)

    def raw(x, other):
        return pp.deviation(pp.support(x, model), other, model["conflict"])

    result = dict(automatic=pp.automatic(raw(batch["automatic"], rivals), batch["prior"]))
    if "supplied" in batch:
        chosen = batch["supplied"]
        result["supplied"] = raw(chosen, rivals)
        # Evaluate the back alone, using the original front's ID as the independent claim.
        result["single"] = raw(chosen[:, 1:], rivals[:, 1:])
    return result


def threshold(values):
    n = len(values) // 3
    if n == 0 or 3 * n != len(values) or not np.isfinite(values).all():
        raise ValueError("Expected three equally sized finite validation groups")
    candidates = np.r_[np.unique(values), np.nextafter(values.max(), np.inf)]
    flags = values[:, None] >= candidates
    fp, random, hard = [part.sum(0) for part in np.split(flags, 3)]
    utility = 3 * hard + random - 6 * fp
    allowed = np.flatnonzero(fp <= n * 0.05)
    i = max(allowed, key=lambda k: (utility[k], -fp[k], hard[k]))
    if i in (0, len(candidates) - 1):
        return float(candidates[i])
    return float((candidates[i - 1] + candidates[i]) / 2)


def measure(values, cut):
    m = performance(values >= cut, values)
    return {
        key: m[key]
        for key in ("n_per_group", "false_flags", "random_detected", "lookalike_detected", "auc")
    }


def utility(m):
    return 3 * m["lookalike_detected"] + m["random_detected"] - 6 * m["false_flags"]


def search(train, truth, val):
    trials = []
    best = None
    for index, (conflict, c) in enumerate(
        product((0.0, 0.25, 0.5, 0.75), (0.001, 0.01, 0.1, 1.0, 10.0)), 1
    ):
        model = fit(train, truth, c, conflict)
        predictions = scores(val, model)
        cuts = {mode: threshold(values) for mode, values in predictions.items()}
        metrics = {mode: measure(values, cuts[mode]) for mode, values in predictions.items()}
        total = sum(utility(m) for m in metrics.values())
        key = (
            total,
            -sum(m["false_flags"] for m in metrics.values()),
            utility(metrics["automatic"]),
            -index,
        )
        record = dict(
            iteration=index, C=c, conflict=conflict, cuts=cuts, utility=total, validation=metrics
        )
        trials.append(record)
        if best is None or key > best[0]:
            best = key, dict(model, **record)
        print(index, total, flush=True)
    return best[1], trials


def evaluate(batch, model, name):
    values = scores(batch, model)
    output = []
    for i, row in enumerate(batch["rows"]):
        record = {
            k: row[k]
            for k in (
                "condition",
                "front",
                "back",
                "front_product",
                "back_product",
                "identified",
                "ambiguous_id",
            )
        }
        record["imprint"] = int(batch["previous"][i])
        for mode, v in values.items():
            record[mode + "_score"] = float(v[i])
            record[mode] = int(v[i] >= model["cuts"][mode])
        output.append(record)
    write_rows(OUT / f"{name}.csv", output)
    results = {k: measure(v, model["cuts"][k]) for k, v in values.items()}
    results["imprint"] = performance(batch["previous"])
    return results


def published(batch, model):
    values = scores(batch, model)["automatic"]
    output = []
    for row, old, v in zip(batch["rows"], batch["previous"], values, strict=True):
        output.append(
            dict(
                example=row["example"],
                label=row["label"],
                product=row["product"],
                identified=row["identified"],
                imprint=int(old),
                score=float(v),
                flag=int(v >= model["cuts"]["automatic"]),
            )
        )
    write_rows(OUT / "published.csv", output)
    pos = [r for r in output if r["label"] == "counterfeit"]
    return dict(
        counterfeits=len(pos),
        detected=sum(r["flag"] for r in pos),
        controls=len(output) - len(pos),
        false_flags=sum(r["flag"] for r in output if r not in pos),
    )


def main():
    setup()
    check_splits()
    OUT.mkdir(exist_ok=True, parents=True)
    bank = gallery_data()
    imprint = load_model(IMPRINT)
    profiles = pp.profiles(bank.embeddings, bank.embeddings)
    x, y = fit_data(profiles)
    val = inputs("val", bank, profiles, imprint)
    with threadpool_limits(limits=1, user_api="blas"):
        model, trials = search(x, y, val)
    model.update(
        version=pp.VERSION,
        imprint_sha256=digest(IMPRINT),
        gallery_key=bank.key,
        matching_faces=int(y.sum()),
        impostors=int((~y).sum()),
    )
    save_json(OUT / "trials.json", trials)
    save_json(MODEL, model)
    # Selection ends here. No test or publication data enters the search.
    report = dict(
        iteration=model["iteration"], verified_accuracy=None, validation=evaluate(val, model, "val")
    )
    report["test"] = evaluate(inputs("test", bank, profiles, imprint), model, "test")
    report["automatic_publications"] = published(
        inputs("published", bank, profiles, imprint), model
    )
    save_json(OUT / "results.json", report)
    print(json.dumps(report["test"]), report["automatic_publications"])


if __name__ == "__main__":
    main()
