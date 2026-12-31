"""Evaluate the frozen selection. Report different enrollment sizes separately."""

import csv
import hashlib
import json
import sys
from collections import Counter

import cv2
import numpy as np
import torch

from package_analysis.models.pack_interior import interior
from package_analysis.reference_matching import assess, product_max
from package_analysis.training.generalization.data import (
    REPORT,
    holdout,
    photo,
    rows_for,
)
from package_analysis.training.generalization.train import Enrolled, partition, read
from package_analysis.training.pack_data import CACHE, OUT
from package_analysis.training.train_verification import claims, metrics


def border_audit(source, rows, products, truth, wrong, split):
    """Keep both the raw V1 probe on the original pairs and a new-pair measurement."""
    original = rows_for(source)
    with np.load(CACHE / source / "features.npz") as f:
        if list(f["uid"]) != [r["uid"] for r in original]:
            raise ValueError("Original feature cache out of order")
        x = f["x"][:, 3]
    ids = {r["uid"]: i for i, r in enumerate(original)}
    refs = [i for i, r in enumerate(original) if r["role"] == "ref"]
    labels = np.array([original[i]["product"] for i in refs])
    sim = x[[ids[r["uid"]] for r in rows]] @ x[refs].T
    raw = product_max(sim, labels, products)
    t = json.loads((OUT / "results.json").read_text())["test"]["controls_thresholds"]["border"]
    with (OUT / f"{split}_predictions.csv").open() as f:
        previous = {r["uid"]: r["wrong_claim"] for r in csv.DictReader(f)}
    previous = np.searchsorted(products, [previous[r["uid"]] for r in rows])

    def accuracy(matrix, negative):
        idx = np.arange(len(truth))
        return float(((matrix[idx, truth] >= t).mean() + (matrix[idx, negative] < t).mean()) / 2)

    # Verify exact equality of the retained input pixels after randomizing the rim.
    unchanged = 0
    rng = np.random.default_rng(450)
    for row in [original[i] for i in refs] + rows:
        im = photo(row)
        border = np.full_like(im, 127)
        border[:10], border[-10:] = im[:10], im[-10:]
        border[:, :10], border[:, -10:] = im[:, :10], im[:, -10:]
        if not np.all(interior(border) == 127):
            raise ValueError("Border information remains")
        altered = rng.integers(0, 256, im.shape, dtype="uint8")
        altered[10:-10, 10:-10] = im[10:-10, 10:-10]
        unchanged += int(np.array_equal(interior(im), interior(altered)))
    return dict(
        raw_original_pairs=accuracy(raw, previous),
        raw_updated_pairs=accuracy(raw, wrong),
        identical_after_random_rim=unchanged,
        checked=len(refs) + len(rows),
    )


def evaluate(source, expanded=False):
    split = "test" if source == "mobile" else "external"
    name = "expanded" if expanded else source
    model = dict(np.load(REPORT / "selected.npz"))
    threshold = float(model["threshold"])
    q, refs = partition(source, split, expanded)
    gallery = Enrolled(refs)
    products = gallery.products
    truth = np.searchsorted(products, [r["product"] for r in q])
    if list(products[truth]) != [r["product"] for r in q]:
        raise ValueError("Missing enrollment")
    print(name, len(q), len(refs), flush=True)
    x, points = read(q)
    local = gallery.compare(x, points)
    mat, neural, geo = gallery.predict(x, local, model)
    pos, neg, wrong = claims(mat, truth)
    result = metrics(mat, truth, threshold)
    result.update(
        references=len(refs),
        products=len(products),
        iteration=int(model["iteration"]),
        model_sha256=hashlib.sha256((REPORT / "selected.npz").read_bytes()).hexdigest(),
        neural_top1=float((neural.argmax(1) == truth).mean()),
        top5=float((np.argsort(-mat, axis=1)[:, :5] == truth[:, None]).any(1).mean()),
    )
    matched, other = Counter(), Counter()
    with (REPORT / (name + "_predictions.csv")).open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "uid",
                "product",
                "predicted",
                "wrong_claim",
                "positive",
                "negative",
                "match_decision",
                "wrong_decision",
            ]
        )
        for i, r in enumerate(q):
            yes, no = [assess(v, threshold) for v in (pos[i], neg[i])]
            matched[yes] += 1
            other[no] += 1
            writer.writerow(
                [
                    r["uid"],
                    r["product"],
                    products[mat[i].argmax()],
                    products[wrong[i]],
                    pos[i],
                    neg[i],
                    yes,
                    no,
                ]
            )
    result.update(
        matched=matched,
        mismatched=other,
        correct_over_all=(matched["Consistent"] + other["Suspicious"]) / (2 * len(q)),
    )
    distance = holdout(q + refs)
    keep = distance > 8
    result["duplicate_audit"] = dict(
        min_phash_distance=int(distance.min()),
        within_four=int((distance <= 4).sum()),
        within_eight=int((~keep).sum()),
        excluding_within_eight=metrics(mat[keep], truth[keep], threshold),
    )
    if not expanded:
        result["border"] = border_audit(source, q, products, truth, wrong, split)
    print(name, result, flush=True)
    altered, changed = read(q, "stress_" + source)
    changed_local = gallery.compare(altered, changed)
    fresh = gallery.predict(altered, changed_local, model)[0]
    a = np.arange(len(q))[:, None]
    idx = np.stack((truth, wrong), axis=1)
    result["background_replacement"] = dict(
        metrics(fresh, truth, threshold),
        same_prediction=float((fresh.argmax(1) == mat.argmax(1)).mean()),
        same_claim_decision=float(
            ((mat[a, idx] >= threshold) == (fresh[a, idx] >= threshold)).mean()
        ),
    )
    print("Background", result["background_replacement"], flush=True)
    (REPORT / (name + ".json")).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    for requested in sys.argv[1:]:
        evaluate("pharmassist" if requested == "expanded" else requested, requested == "expanded")
