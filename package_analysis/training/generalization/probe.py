"""Recalibrate the original ten-pixel ResNet border probe on the same claims at each stage."""

import json

import cv2
import numpy as np
import torch

from package_analysis.models.pack_interior import aligned, foreground, interior
from package_analysis.models.pack_tokens import Tokens
from package_analysis.reference_matching import product_max
from package_analysis.training.generalization.data import REPORT, WORK, photo, rows_for
from package_analysis.training.generalization.features import normalize
from package_analysis.training.pack_data import OUT
from package_analysis.training.pack_features import embed, encoder
from package_analysis.training.train_verification import calibrate, claims, load, scores


def rim(im):
    border = np.full_like(im, 127)
    border[:10], border[-10:] = im[:10], im[-10:]
    border[:, :10], border[:, -10:] = im[:, :10], im[:, -10:]
    return cv2.resize(border, (224, 224))


def encode(source, net, tokens):
    rows = rows_for(source)
    rows = [r for r in rows if r["role"] == "ref" or r["split"] != "train"]
    result = []
    for i in range(0, len(rows), 16):
        batch = rows[i : i + 16]
        original = [photo(r) for r in batch]
        frames = [interior(im) for im in original]
        _, grid = tokens(normalize(frames, 252))
        crops = [aligned(im, foreground(t, im.shape)) for im, t in zip(frames, grid.cpu().numpy())]
        views = [frames, crops] + ([original] if source == "extra" else [])
        x = embed(net, tokens.device, [rim(im) for pair in zip(*views) for im in pair])
        result.append(x.reshape(len(batch), len(views), 512))
        if i % 96 == 0:
            print(source, i, len(rows), flush=True)
    np.savez(WORK / (source + "_rim.npz"), x=np.concatenate(result), uid=[r["uid"] for r in rows])


def probes(source, expanded=False):
    data = load(source)
    baseline = scores(data, dict(np.load(OUT / "selected.npz")))
    _, _, negative = claims(baseline, data.truth)
    with np.load(WORK / (source + "_rim.npz")) as f:
        indices = {uid: i for i, uid in enumerate(f["uid"])}
        x = f["x"]
    refs = [indices[r["uid"]] for i, r in enumerate(data.rows) if data.ref[i]]
    keep = data.split[data.q] != "train"
    q = [indices[data.rows[i]["uid"]] for i in data.q[keep]]
    mats = {"raw": data.reduce(data.x[data.q[keep], 3] @ data.x[data.ref, 3].T)}
    for i, k in enumerate(("after_trim", "after_alignment")):
        mats[k] = data.reduce(x[q, i] @ x[refs, i].T)
    if expanded:
        rows = rows_for("extra")
        with np.load(WORK / "extra_rim.npz") as f:
            if list(f["uid"]) != [r["uid"] for r in rows]:
                raise ValueError("Expanded enrollment out of order")
            extra = f["x"]
        labels = np.array([r["product"] for r in rows])
        for i, k in enumerate(("after_trim", "after_alignment", "raw")):
            query = x[q, i] if i < 2 else data.x[data.q[keep], 3]
            additional = product_max(query @ extra[:, i].T, labels, data.products)
            mats[k] = np.maximum(mats[k], additional)
    idx = np.arange(len(q))
    return data.split[data.q[keep]], {
        k: (mat[idx, data.truth[keep]], mat[idx, negative[keep]]) for k, mat in mats.items()
    }


def audit():
    report = {}
    cuts = {}
    for source, part in (("mobile", "test"), ("pharmassist", "external"), ("expanded", "external")):
        split, matrices = probes("pharmassist", True) if source == "expanded" else probes(source)
        results = {}
        for k, (p, n) in matrices.items():
            if source == "mobile":
                cuts[k] = calibrate(p[split == "val"], n[split == "val"])
            t = cuts[k]
            pos = p[split == part] >= t
            neg = n[split == part] >= t
            results[k] = dict(
                threshold=t,
                balanced=float((pos.mean() + 1 - neg.mean()) / 2),
                accepted_matches=int(pos.sum()),
                accepted_wrong=int(neg.sum()),
                queries=len(pos),
            )
        report[source] = results
    print(report)
    (REPORT / "border_probes.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    net, device = encoder()
    tokens = Tokens(device)
    for name in ("mobile", "pharmassist", "extra"):
        encode(name, net, tokens)
    audit()
