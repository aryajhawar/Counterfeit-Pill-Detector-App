"""Symmetric visual evidence and a learned gate over three frozen branches."""
import cv2
import numpy as np
from scipy.special import expit, softmax

from pill_recognition.models.imprint_screen import evidence
from pill_recognition.models.surface import interior
from pill_recognition.models.surface_screen import measurements

VERSION = "adaptive_v1"
BRANCHES = ("pair", "imprint", "surface")


def quality(path):
    """Interior edge and contrast measurements, with no metadata or border pixels."""
    gray = cv2.cvtColor(interior(path), cv2.COLOR_BGR2GRAY)
    edges = cv2.Laplacian(cv2.GaussianBlur(gray,(3,3),.7),cv2.CV_32F)
    return np.log1p([edges.std(),gray.std()])


def features(imprint, surface, heads, surface_heads, gaps, pixels):
    """Use raw component outputs. Imprint and surface composite scores are excluded."""
    texture, _ = measurements(surface,surface_heads)
    raw, paired, proposals, _ = evidence(imprint.alt,imprint.chosen,heads["full"])
    best = proposals.max(2)
    margin = best-np.partition(proposals,-2,axis=2)[:,:,-2]
    deficit = np.maximum(0,best-paired)
    match = proposals.argmax(2)
    ids = np.take_along_axis(imprint.ids,match[:,:,None],axis=2).squeeze(2)//2
    consensus = (ids[:,0]==ids[:,1]).astype(float)
    # A common product may be a close second on both faces. Check all 15 x 15
    # assignments, allowing only opposite catalog faces of the same product.
    compatible = (imprint.ids[:,0,:,None] ^ 1) == imprint.ids[:,1,None,:]
    regret = np.maximum(best[:,:,None]-proposals,0)
    cost = regret[:,0,:,None]+regret[:,1,None,:]
    shared = np.where(compatible,cost,np.inf).min((1,2))
    base = np.array([float(r.get("anomaly_score",r.get("score"))) for r in imprint.rows])
    if np.any(gaps < 0):
        raise ValueError("Negative ranking gap")
    # Strength and uniqueness of each alternative help distinguish uncertain OCR
    # from positive identification of an incompatible face.
    result = dict(pair=base, ambiguity=-np.log(gaps+.01),
                  conflict=np.log1p(raw["conflict"]), drop=np.log1p(raw["drop"]),
                  weak=raw["weak"], mean=raw["mean"], strong=paired.max(1),
                  support=best.min(1), peak=best.max(1), disagreement=1-consensus,
                  margin=margin.min(1), separation=margin.max(1),
                  exclusive=np.log1p((deficit*margin).max(1)),
                  shared=np.log1p(np.minimum(shared,8)), no_overlap=~np.isfinite(shared),
                  rank=(proposals>paired[:,:,None]+.001).sum(2).max(1).astype(float),
                  focus=pixels[:,:,0].min(1), contrast=pixels[:,:,1].min(1),
                  focus_gap=np.ptp(pixels[:,:,0],axis=1),
                  tilt=np.ptp(paired,axis=1))
    for name in ("print","text"):
        other, *_ = evidence(imprint.alt,imprint.chosen,heads[name])
        result[name+"_conflict"] = np.log1p(other["conflict"])
        result[name+"_weak"] = other["weak"]
    for name in ("joint","worst","reference","coating","texture","cnn","marks"):
        result[name] = texture[name]
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("Invalid adaptive input")
    return result


def matrix(raw, keys):
    values = np.column_stack([raw[k] for k in keys]).astype(float)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite ensemble input")
    return values


def standardize(x, center, scale):
    if not np.isfinite(scale).all() or np.any(np.asarray(scale)<=0):
        raise ValueError("Invalid ensemble scales")
    return np.clip((x-center)/scale,-4,4)


def predict(raw, state):
    x = standardize(matrix(raw,state["keys"]),state["center"],state["scale"])
    branch = x @ state["coef"] + state["bias"]
    gate = x @ state["gate"] + state["prior"]
    weights = softmax(gate,axis=1)
    # Each branch is a separately fitted logit, so agreement increases the
    # combined evidence without requiring equal calibration of the raw scores.
    logits = (weights*branch).sum(1) + state["offset"]
    if not np.isfinite(logits).all() or weights.shape[1]!=len(BRANCHES):
        raise ValueError("Invalid ensemble output")
    return expit(logits),weights
