"""Select a post-identification anomaly detector on validation controls only."""
import argparse
import csv
import hashlib
import json
from collections import Counter

import cv2
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from pill_recognition.models.pair_anomaly import (
    VERSION, combine, components, interior, normalize, pair_features, research_label,
)
from pill_recognition.training.anomaly_data import (
    MODEL, OUT, check_splits, controls, dependencies, reference_evidence,
)
from pill_recognition.training.screen_features import DATA, ROOT, ranked, unlabeled
from pill_recognition.training.v7_features import Images
from pill_recognition.training.v9_features import setup


def pair_data(split):
    q, front, back = controls(split)
    pixels = np.array([[interior(p) for p in pair] for pair in q.paths])
    def paired(values):
        return np.stack([values[front, 0], values[back, 1]], axis=1)
    gallery = Images(DATA/"reference_gallery.csv", gallery=True)
    x = pair_features(paired(pixels), paired(q.embeddings), gallery.embeddings)
    return x, paired(q.paths), np.column_stack([q.ids[front], q.ids[back]])


def fit(x):
    """First third is product-matched. The next two are random and lookalike swaps."""
    n = len(x)//3
    y = np.arange(len(x)) >= n
    weights = np.where(y, 0.5, 1.)
    u = np.log1p(100*np.maximum(x, 0))
    center, scale = u[:n].mean(0), u[:n].std(0).clip(.01)
    z = np.clip((u-center)/scale, -8, 8)
    state = dict(center=center.tolist(), scale=scale.tolist(), linear={}, boost={},
                 precision=LedoitWolf().fit(z[:n]).precision_.tolist())
    for name, cols in [("interior", slice(0,6)), ("cnn", slice(6,None)), ("joint", slice(None))]:
        model = LogisticRegression(C=.3, max_iter=500).fit(z[:, cols], y, sample_weight=weights)
        coef = np.zeros(z.shape[1])
        coef[cols] = model.coef_[0]
        state["linear"][name] = dict(coef=coef.tolist(), bias=float(model.intercept_[0]))
    # Store the fitted shallow trees as plain numbers, without loading pickles at inference.
    for depth in (1, 2, 3):
        model = GradientBoostingClassifier(max_depth=depth, n_estimators=64, min_samples_leaf=15,
                                           learning_rate=.09, random_state=731, init="zero")
        model.fit(z, y, sample_weight=weights)
        trees = []
        for estimator in model.estimators_.ravel():
            t = estimator.tree_
            trees.append([a.tolist() for a in (t.feature, t.threshold, t.children_left,
                                               t.children_right, t.value[:,0,0]*model.learning_rate)])
        name = f"boost{depth}"
        state["boost"][name] = dict(bias=0., trees=trees)
        raw = components(state, x, np.zeros(len(x)), np.zeros(len(x)))
        np.testing.assert_allclose(raw[name], model.decision_function(z), atol=1e-6)
    return state


def evaluate_split(split, state, workers):
    x, paths, truth = pair_data(split)
    n = len(x)//3
    matched = reference_evidence(ranked(DATA/f"{split}_pairs.csv", workers))
    swapped = reference_evidence(unlabeled(paths[n:], workers))
    winners, gap, discrepancy = [np.concatenate([a,b]) for a,b in zip(matched[:3],swapped[:3])]
    limits = matched[3]
    scores = components(state, x, discrepancy, gap)
    legacy = (gap <= limits["min_gap"]) | (discrepancy >= limits["max_discrepancy"])
    evidence = np.column_stack([gap, discrepancy, x[:, 0], x[:, 1], x[:, -3]])
    return scores, legacy, winners, truth, paths, gap <= limits["min_gap"], evidence


def performance(flags, scores=None):
    matched, random, hard = np.split(flags, 3)
    spec = float(1-matched.mean())
    sens = float((random.mean()+hard.mean())/2)
    out = dict(n_per_group=len(matched), false_flags=int(matched.sum()),
               random_detected=int(random.sum()), lookalike_detected=int(hard.sum()),
               specificity=spec, sensitivity=sens, balanced_accuracy=(spec+sens)/2,
               accuracy=float((len(matched)-matched.sum()+random.sum()+hard.sum())/len(flags)))
    if scores is not None:
        out["auc"] = float(roc_auc_score(np.arange(len(flags)) >= len(matched), scores))
    return out


def cutoff(scores):
    """Maximize balanced accuracy with at most 10% false flags on matched validation pairs."""
    n = len(scores)//3
    thresholds = np.r_[np.unique(scores), np.nextafter(scores.max(), np.inf)]
    flags = scores[:, None] >= thresholds
    fp = flags[:n].sum(0)
    hits = flags[n:].sum(0)
    valid = np.flatnonzero(fp <= n*.1)
    # Twice the cost for a false positive since there are two control sets.
    return float(thresholds[max(valid, key=lambda i: (hits[i]-2*fp[i], -fp[i]))])


def candidates():
    yield {"reference": 1}
    yield {"reference": 1, "ambiguity": .5}
    for name in ("distance", "cnn", "interior", "joint", "boost1", "boost2", "boost3"):
        yield {"reference": 1, name: 1}
    for name in ("joint", "boost2", "boost3"):
        for strength in (2, 4):
            yield {"reference": 1, "ambiguity": .25, name: strength}
    for strength in (1, 2, 4):
        yield {"reference": 1, "joint": strength, "boost2": strength}
    yield {"reference": 1, "boost2": 3, "distance": .5}
    yield {"reference": 1, "joint": 2, "boost3": 2, "ambiguity": .5}


def select(raw):
    # Robust location and scale are part of validation calibration, never test statistics.
    scalers = {}
    for k,v in raw.items():
        lo, mid, hi = np.percentile(v, [25,50,75])
        scalers[k] = [float(mid), max(float((hi-lo)/2), .001)]
    scores = normalize(raw, scalers)
    log, best = [], None
    for i, weights in enumerate(candidates(), 1):
        risk = combine(scores, weights)
        threshold = cutoff(risk)
        result = performance(risk >= threshold, risk)
        log.append(dict(iteration=i, weights=weights, threshold=threshold, **result))
        print(i, weights, result, flush=True)
        key = (result["balanced_accuracy"], result["auc"])
        if best is None or key > best:
            best, winner = key, log[-1]
        if i >= 10 and i-winner["iteration"] >= 5:
            break
    return winner, scalers, log


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")


def shortcut_audit(paths, flags):
    """Fixed nuisance-only diagnostics. These values never enter the fitted model."""
    def measure(path):
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None or min(image.shape) <= 16:
            raise ValueError("Invalid control image")
        edge = np.ones_like(image, dtype=bool)
        edge[8:-8, 8:-8] = False
        return np.log(path.stat().st_size), image[edge].mean()

    values = {path: np.array(measure(path)) for path in set(paths.flat)}
    differences = np.array([abs(values[a]-values[b]) for a,b in paths])
    swapped = np.arange(len(paths)) >= len(paths)//3
    auc = {name: float(roc_auc_score(swapped, scores)) for name, scores in
           zip(("log_file_size_difference", "border_brightness_difference"), differences.T)}
    return dict(auc=auc, common_bins=balanced_bins(differences, flags))


def balanced_bins(differences, flags):
    """Post hoc sensitivity analysis with a shared distribution of nuisance features."""
    cuts = np.percentile(differences, [25, 50, 75], axis=0)
    file_size, border = [np.searchsorted(c, x) for c, x in zip(cuts.T, differences.T)]
    bins = np.split(file_size * 4 + border, 3)
    totals = np.stack([np.bincount(ids, minlength=16) for ids in bins])
    common = totals.min(axis=0)
    if not common.sum():
        return None
    # Weight each condition to the smallest count in each occupied joint bin.
    rates = []
    for ids, group, counts in zip(bins, np.split(flags, 3), totals):
        rates.append(float(np.average(group, weights=common[ids] / counts[ids])))
    match, random, hard = rates
    return dict(quartiles=cuts.tolist(), common_count_per_group=int(common.sum()),
                false_flag_rate=match, random_detection_rate=random, lookalike_detection_rate=hard,
                balanced_accuracy=(1-match+(random+hard)/2)/2)


def report_split(split, model, batch):
    raw, legacy, winners, truth, paths, weak_id, evidence = batch
    scores = combine(normalize(raw, model["scalers"]), model["weights"])
    flags = scores >= model["threshold"]
    n = len(flags)//3
    correct = winners[:n] == truth[:n,0]
    labels = np.array([research_label(f, w) for f,w in zip(flags, weak_id)])
    groups = ("matched","random","lookalike")
    with (OUT/f"{split}.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["condition","front","back","front_product","back_product","identified",
                         "anomaly_score","flagged","research_label","legacy_review_or_inconclusive",
                         "ambiguous_id", "ranking_gap", "reference_discrepancy", "aspect_difference",
                         "color_difference", "shared_reference_penalty"])
        for i, (a,b) in enumerate(paths):
            writer.writerow([groups[i//n], a.relative_to(ROOT),
                             b.relative_to(ROOT), *truth[i], winners[i], float(scores[i]),
                             int(flags[i]), labels[i], int(legacy[i]),
                             int(weak_id[i]), *evidence[i]])
    return dict(legacy=performance(legacy), selected=performance(flags, scores),
                shortcut_audit=shortcut_audit(paths, flags),
                matched_product_ids=len(set(truth[:n,0])),
                repeated_controls=int((paths[n:2*n,1] == paths[2*n:,1]).sum()),
                correctly_identified=int(correct.sum()),
                decisions={name:dict(Counter(rows)) for name,rows in zip(groups,np.split(labels,3))},
                correct_id_real_looking=int((correct & (labels[:n]=="real_looking")).sum()),
                wrong_id_real_looking=int((~correct & (labels[:n]=="real_looking")).sum()))


def train(workers):
    check_splits()
    x, _, _ = pair_data("train")
    state = fit(x)
    val = evaluate_split("val", state, workers)
    winner, scalers, history = select(val[0])
    weights = winner["weights"]
    if "distance" not in weights:
        state.pop("precision")
    for group in ("linear", "boost"):
        state[group] = {k:v for k,v in state[group].items() if k in weights}
    model = dict(version=VERSION, depends=dependencies(), state=state, weights=weights,
                 scalers=scalers, threshold=winner["threshold"])
    save_json(MODEL, model)
    save_json(OUT/"iterations.json", history)
    report = dict(task=VERSION, verified_counterfeit_accuracy=None, selection_iteration=winner["iteration"],
                  iterations=len(history), training_matches=len(x)//3, training_controls=2*len(x)//3,
                  validation=report_split("val", model, val))
    print(report, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--evaluate", action="store_true", help="Evaluate the frozen winner and published pairs")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Positive worker count required")
    setup()
    if not args.evaluate:
        save_json(OUT/"validation.json", train(args.workers))
        return
    from pill_recognition.scripts.screen_anomaly import load_model, score_pairs
    check_splits()
    model = load_model(MODEL)
    report = report_split("test", model, evaluate_split("test", model["state"], args.workers))
    report["model_sha256"] = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    report["verified_counterfeit_accuracy"] = None
    print(report, flush=True)
    folder = DATA/"dual_view"
    with (folder/"pairs.csv").open() as f:
        rows = list(csv.DictReader(f))
    pairs = [(folder/r["view_a"], folder/r["view_b"]) for r in rows]
    results = score_pairs(pairs, model, args.workers)
    published = []
    for row, result in zip(rows, results):
        published.append(dict(example=row["example"], source=row["source"], product=row["product"],
                              label=row["published_label"], score=result["anomaly_score"],
                              flagged=result["flagged"], research_label=result["research_label"],
                              identified=result["identified_product"], ambiguous_id=result["ambiguous_id"],
                              ranking_gap=result["ranking_gap"], evidence=result["evidence"]))
    report["published_examples"] = published
    save_json(OUT/"test.json", report)


if __name__ == "__main__":
    main()
