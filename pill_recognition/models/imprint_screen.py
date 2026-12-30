"""Fuse single-face support into an order-independent, post-identification flag."""
import numpy as np
from scipy.special import expit

from pill_recognition.models.pair_anomaly import research_label


def support(x, head):
    """Positive values favor the reference. These are not authenticity probabilities."""
    z = np.clip((x - head["center"]) / head["scale"], -6., 6.)
    return z @ head["coef"] + head["intercept"]


def evidence(alt, chosen, head):
    """Require opposite faces of ONE product, allowing either input order."""
    proposed = support(alt, head)
    assigned = support(chosen, head)
    if not (np.isfinite(proposed).all() and np.isfinite(assigned).all()):
        raise ValueError("Invalid imprint support")
    # Rows index photographs, columns index references. Select by total support.
    direct = np.diagonal(assigned, axis1=1, axis2=2)
    crossed = np.diagonal(assigned[:,:,::-1], axis1=1, axis2=2)
    swap = crossed.sum(1) > direct.sum(1)
    tied = crossed.sum(1) == direct.sum(1)
    paired = np.where(swap[:,None], crossed, direct)
    paired = np.where(tied[:,None], .5*(direct+crossed), paired)
    best = proposed.max(2)
    loss = np.maximum(best-paired, 0)
    # A strong competing imprint is more informative than two weak matches.
    conflict = loss * expit(best)
    scores = dict(weak=-paired.min(1), mean=-paired.mean(1),
                  drop=loss.max(1), conflict=conflict.max(1),
                  total=conflict.sum(1), absent=-best.min(1))
    return scores, paired, proposed, swap


def signals(base, alt, chosen, heads):
    scores = {"base":np.asarray(base, dtype=float)}
    for name, head in heads.items():
        raw, *_ = evidence(alt, chosen, head)
        scores.update({name+"_"+k:v for k,v in raw.items()})
    return scores


def fuse(raw, params):
    """Use bounded contributions to avoid a single extreme logit overwhelming other evidence."""
    weights = params["weights"]
    if not weights or any(w <= 0 for w in weights.values()):
        raise ValueError("Invalid fusion weights")
    values = []
    for key, weight in weights.items():
        mid, spread = params["scales"][key]
        if not np.isfinite([mid, spread]).all() or spread <= 0 or not np.isfinite(raw[key]).all():
            raise ValueError("Invalid calibration or input")
        values.append(weight*expit((raw[key]-mid)/spread))
    result = sum(values)/sum(weights.values())
    if not np.isfinite(result).all():
        raise ValueError("Invalid anomaly score")
    return result


def baseline(data):
    values = np.array([float(r.get("anomaly_score", r.get("score"))) for r in data.rows])
    flags = np.array([bool(int(r["flagged"])) for r in data.rows])
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite baseline scores")
    return values, flags


def predict(data, model):
    previous, flags = baseline(data)
    raw = signals(previous, data.alt, data.chosen, model["heads"])
    scores = fuse(raw, model)
    alert = scores >= model["threshold"]
    _, paired, competing, swap = evidence(data.alt, data.chosen, model["heads"]["full"])
    top = competing.argmax(2)
    best = np.take_along_axis(data.ids, top[:,:,None], axis=2).squeeze(2)
    names = data.gallery[best//2]
    rows = []
    for i,r in enumerate(data.rows):
        weak = bool(int(r["ambiguous_id"]))
        rows.append(dict(identified=r["identified"], baseline_score=float(previous[i]),
                         baseline_flag=int(flags[i]), anomaly_score=float(scores[i]),
                         flagged=int(alert[i]), ambiguous_id=int(weak),
                         research_label=research_label(alert[i], weak), reversed_faces=bool(swap[i]),
                         front_support=float(paired[i,0]), back_support=float(paired[i,1]),
                         front_alternative=str(names[i,0]), back_alternative=str(names[i,1]),
                         front_best_support=float(competing[i,0].max()),
                         back_best_support=float(competing[i,1].max())))
    return rows, alert, scores
