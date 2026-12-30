"""Symmetric pair and reference comparisons for the frozen surface screen."""
import numpy as np
from scipy.special import expit

from pill_recognition.models.imprint_screen import baseline, fuse
from pill_recognition.models.pair_anomaly import research_label
from pill_recognition.models.surface import COAT, HAND, distances


def linear(x, model):
    if not np.isfinite(x).all():
        raise ValueError("Invalid surface input")
    z = np.clip((x - model["center"])/model["scale"], -6, 6)
    value = z @ model["coef"] + model["bias"]
    if not np.isfinite(value).all():
        raise ValueError("Nonfinite surface score")
    return value


def mark_scores(features, head):
    return expit(linear(features[...,COAT:HAND],head))


def measurements(data, heads):
    query, ref = data.query, data.ref
    x = distances(query[:,0], query[:,1])
    # Evaluate both assignments. A two-color capsule may appear flipped.
    face_logits = linear(distances(query[:,:,None,:],ref[:,None,:,:]), heads["reference"])
    straight = np.diagonal(face_logits,axis1=1,axis2=2)
    reverse = np.diagonal(face_logits[:,:,::-1],axis1=1,axis2=2)
    mean = np.minimum(straight.mean(1),reverse.mean(1))
    worst = np.minimum(straight.max(1),reverse.max(1))
    marks = mark_scores(query, heads["marks"])
    previous, _ = baseline(data)
    values = dict(imprint=previous, reference=mean, worst=worst, marks=marks.max(1))
    for name in ("texture","coating","cnn","joint","hard"):
        values[name] = linear(x,heads[name])
    return values, marks


def predict(data, model):
    raw, marks = measurements(data,model["heads"])
    scores = fuse(raw,model)
    flags = scores >= model["threshold"]
    _, previous = baseline(data)
    results = []
    for i,r in enumerate(data.rows):
        weak = bool(int(r["ambiguous_id"]))
        results.append(dict(identified=r["identified"], ambiguous_id=int(weak),
                            imprint_score=float(raw["imprint"][i]), imprint_flag=int(previous[i]),
                            surface_pair_logit=float(raw["joint"][i]),
                            surface_reference_logit=float(raw["reference"][i]),
                            worst_face_logit=float(raw["worst"][i]),
                            front_mark_score=float(marks[i,0]),back_mark_score=float(marks[i,1]),
                            mark_review=bool(raw["marks"][i] >= model["mark_threshold"]),
                            anomaly_score=float(scores[i]), flagged=int(flags[i]),
                            research_label=research_label(flags[i],weak)))
    return results, flags, scores
