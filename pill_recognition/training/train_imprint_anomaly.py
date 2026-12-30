"""Fit imprint verifiers on train and select fusion on validation only."""
import argparse
import csv
import json
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression

from pill_recognition.models.imprint_anomaly import WIDTH
from pill_recognition.models.imprint_screen import baseline, fuse, predict, signals
from pill_recognition.training.anomaly_data import check_splits
from pill_recognition.training.imprint_data import (
    BASE, MODEL, OUT, digest, evaluation, setup, training,
)
from pill_recognition.training.train_anomaly import performance, save_json, shortcut_audit


def fit(ids, x, correct):
    # Include one known face per training photo. Other shortlisted products are impostors.
    # Discard the other face of the same ID, which may be indistinguishable.
    neg = ids[:,:WIDTH]//2 != correct[:,None]//2
    positive = x[np.arange(len(x)), WIDTH+correct%2]
    data = np.concatenate([positive, x[:,:WIDTH][neg]]).astype(float)
    labels = np.arange(len(data)) < len(x)
    center, scale = data.mean(0), data.std(0).clip(.001)
    z = np.clip((data-center)/scale, -6, 6)
    heads = {}
    for name, cols in (("text", np.arange(16,24)), ("print", np.r_[0:32,35]),
                       ("full", np.arange(36))):
        model = LogisticRegression(C=.05, class_weight="balanced", max_iter=500)
        model.fit(z[:,cols], labels)
        coef = np.zeros(z.shape[1])
        coef[cols] = model.coef_[0]
        np.testing.assert_allclose(z @ coef, model.decision_function(z[:,cols])-model.intercept_[0],
                                   atol=1e-7)
        heads[name] = dict(center=center.tolist(), scale=scale.tolist(), coef=coef.tolist(),
                           intercept=float(model.intercept_[0]))
    return heads, dict(training_faces=len(positive), competing_faces=int(neg.sum()))


def candidates():
    # Fixed order and budget. Increase the importance of alternate-face explanations,
    # then add an absolute support check for unfamiliar or poorly matched imprints.
    for key in ("text_drop","print_drop","full_drop","full_conflict","print_conflict",
                "full_total","full_weak","print_weak"):
        yield {"base":1, key:1}
    for strength in (.5, 2, 4):
        yield {"base":1, "full_conflict":strength}
    for strength in (.25, .5, 1):
        yield {"base":1, "full_conflict":1, "full_weak":strength}
    for key in ("print_weak","print_mean","text_drop","print_conflict","full_mean","full_absent"):
        yield {"base":1, "full_conflict":1, key:.5}


def choose_threshold(scores, false_limit, random_floor):
    """Prefer lookalike sensitivity at the baseline false-alarm budget."""
    n = len(scores)//3
    cuts = np.unique(scores)
    flags = scores[:,None] >= cuts
    fp, random, hard = [group.sum(0) for group in np.split(flags,3)]
    allowed = np.flatnonzero((fp <= false_limit) & (random >= random_floor))
    if not len(allowed):
        return None
    # Matched and mismatch classes have equal weight. Four of five mismatch points
    # go to lookalikes, the prespecified target of this experiment.
    objective = 4*hard + random - 5*fp
    idx = max(allowed, key=lambda i: (objective[i], hard[i], -fp[i]))
    if idx == 0:
        return float(cuts[idx])
    return float((cuts[idx]+cuts[idx-1])/2)


def select(raw, previous):
    n = len(previous)//3
    old = performance(previous)
    false_limit = min(int(n*.1), old["false_flags"])
    random_floor = int(np.ceil(.95*n))
    scales = {}
    for key,x in raw.items():
        low, mid, high = np.percentile(x,[10,50,90])
        scales[key] = [float(mid), max(float(high-low)/3, .01)]
    log, best, best_key = [], None, None
    for i,weights in enumerate(candidates(),1):
        params = dict(weights=weights, scales={k:scales[k] for k in weights})
        scores = fuse(raw, params)
        cutoff = choose_threshold(scores, false_limit, random_floor)
        row = dict(iteration=i, weights=weights, threshold=cutoff)
        if cutoff is not None:
            metrics = performance(scores >= cutoff, scores)
            row.update(metrics)
            key = (4*metrics["lookalike_detected"] + metrics["random_detected"] -
                   5*metrics["false_flags"], metrics["lookalike_detected"], metrics["auc"])
            if best_key is None or key > best_key:
                best_key = key
                best = dict(**params, threshold=cutoff, iteration=i)
        log.append(row)
        print(row, flush=True)
        if best and i >= 12 and i-best["iteration"] >= 5:
            break
    if not best:
        raise ValueError("No candidate met validation safety limits")
    return best, log


def report(split, data, model):
    rows, flags, scores = predict(data, model)
    prior, old = baseline(data)
    result = dict(verified_counterfeit_accuracy=None, model_sha256=digest(MODEL))
    if split == "published":
        examples = [dict(example=r["example"], source=r["source"], label=r["label"],
                         product=r["product"], **row) for row,r in zip(rows,data.rows)]
        result["examples"] = examples
        result["decisions"] = {label:dict(Counter(r["research_label"] for r in examples
                                                if r["label"]==label))
                               for label in sorted({r["label"] for r in examples})}
    else:
        fields = ("condition","front","back","front_product","back_product")
        with (OUT/f"{split}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, [*fields,*rows[0]], lineterminator="\n")
            writer.writeheader()
            for r, row in zip(data.rows, rows):
                writer.writerow({**{k:r[k] for k in fields}, **row})
        result.update(baseline=performance(old,prior), selected=performance(flags,scores),
                      shortcut_audit=shortcut_audit(data.paths,flags))
        for name, ix in zip(("matched","random","lookalike"),np.split(np.arange(len(rows)),3)):
            result[name] = dict(new_flags=int((~old[ix]&flags[ix]).sum()),
                                removed_flags=int((old[ix]&~flags[ix]).sum()),
                                decisions=dict(Counter(rows[i]["research_label"] for i in ix)))
    save_json(OUT/f"{split}.json", result)
    print(split, result.get("selected", result.get("decisions")), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Positive worker count required")
    setup()
    check_splits()
    if args.evaluate:
        from pill_recognition.scripts.screen_imprint import load_model
        model = load_model(MODEL)
        for split in ("test","published"):
            report(split, evaluation(split, args.workers), model)
        return
    heads, counts = fit(*training(args.workers))
    data = evaluation("val", args.workers)
    values, flags = baseline(data)
    best, history = select(signals(values,data.alt,data.chosen,heads), flags)
    model = dict(version="imprint_screen_v1", base_sha256=digest(BASE/"selected.json"),
                 heads=heads, **best, **counts)
    save_json(MODEL, model)
    save_json(OUT/"iterations.json", history)
    report("val", data, model)


if __name__ == "__main__":
    main()
