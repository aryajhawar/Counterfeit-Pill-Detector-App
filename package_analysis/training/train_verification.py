"""Select package verification models on held-out products and freeze before testing."""

import csv
import json
from collections import Counter
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from package_analysis.metadata_extraction import text_scores
from package_analysis.reference_matching import assess, fuse, product_max, similarity
from package_analysis.training.pack_data import CACHE, OUT, manifest

UNSEEN = "realme 6"


def load(source):
    rows = manifest(source)
    folder = CACHE / source
    ocr = {r["uid"]: r for r in map(json.loads, (folder / "text.jsonl").read_text().splitlines())}
    geometry = json.loads((folder / "geometry.json").read_text())
    with np.load(folder / "features.npz") as f:
        x, art = f["x"], f["local"]
        if list(f["uid"]) != [r["uid"] for r in rows] or len(rows) != len(set(f["uid"])):
            raise ValueError("Feature order or duplicate image")
    labels = np.array([r["product"] for r in rows])
    split = np.array([r["split"] for r in rows])
    camera = np.array([r["camera"].rstrip("\x00") for r in rows])
    ref = np.array([r["role"] == "ref" for r in rows])
    q = np.flatnonzero(~ref)
    products = np.unique(labels[ref])
    if set(labels) != set(products) or any(len(set(split[labels == k])) != 1 for k in products):
        raise ValueError("Missing reference or product overlap")
    texts = [ocr[r["uid"]] for r in rows]
    text = text_scores([texts[i] for i in q], [texts[i] for i in np.flatnonzero(ref)])

    def reduce(values):
        return product_max(values, labels[ref], products)

    truth = np.array([list(products).index(k) for k in labels[q]])
    return SimpleNamespace(
        source=source,
        rows=rows,
        x=x,
        ref=ref,
        q=q,
        camera=camera,
        truth=truth,
        split=split,
        labels=labels,
        products=products,
        reduce=reduce,
        localized=np.array([geometry[rows[i]["uid"]] for i in q]),
        art=reduce(art),
        text=reduce(text),
        texts=texts,
    )


def fit(d, i, width, margin):
    torch.manual_seed(2400 + i)
    keep = (d.split == "train") & (d.camera != UNSEEN)
    x = torch.tensor(d.x[keep, :2])
    ids = torch.tensor(np.unique(d.labels[keep], return_inverse=True)[1].ravel())
    same = ids[:, None] == ids[None, :]
    diag = torch.eye(len(x), dtype=torch.bool)
    if (same.sum(1) < 2).any():
        raise ValueError("Triplets need two photographs per class")
    mean = x.mean((0, 1))
    projection = torch.nn.Linear(512, width, bias=False)
    optimizer = torch.optim.AdamW(projection.parameters(), lr=0.002, weight_decay=0.04)
    for epoch in range(28):
        # Alternate original and randomized padding independently for each photograph.
        features = x[torch.arange(len(x)), torch.randint(2, (len(x),))]
        z = F.normalize(projection(features - mean))
        cos = z @ z.T
        positive = cos.masked_fill(~same | diag, 2).min(1).values
        negative = cos.masked_fill(same, -2).max(1).values
        loss = F.relu(margin + negative - positive).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return dict(projection=projection.weight.detach().numpy(), mean=mean.numpy())


def scores(d, model, view=0):
    visual = d.reduce(similarity(d.x[d.q, view], d.x[d.ref, 0], model))
    return fuse(visual, d.art, d.text, model)


def claims(matrix, truth):
    index = np.arange(len(matrix))
    positive = matrix[index, truth]
    other = matrix.copy()
    other[index, truth] = -np.inf
    wrong = other.argmax(1)
    return positive, other[index, wrong], wrong


def calibrate(pos, neg):
    values = np.unique(np.r_[pos, neg])
    cuts = np.r_[values[0] - 0.001, (values[1:] + values[:-1]) / 2, values[-1] + 0.001]
    utility = (pos[:, None] >= cuts).sum(0) + (neg[:, None] < cuts).sum(0)
    best = np.flatnonzero(utility == utility.max())
    return float(cuts[best[len(best) // 2]])


def metrics(mat, truth, threshold):
    pos, neg, _ = claims(mat, truth)
    correct = int((mat.argmax(1) == truth).sum())
    return dict(
        n=len(pos),
        correct=correct,
        top1=correct / len(pos),
        balanced=float(((pos >= threshold).mean() + (neg < threshold).mean()) / 2),
        false_accept=int((neg >= threshold).sum()),
        false_reject=int((pos < threshold).sum()),
    )


def select(d):
    v = d.split[d.q] == "val"
    best = None
    runs = []
    for width, margin, blend in [
        (64, 0.15, 0.15),
        (96, 0.2, 0.25),
        (128, 0.3, 0.35),
        (192, 0.35, 0.45),
    ]:
        for art, ocr in [(0, 0), (0.35, 0), (0.2, 0.2), (0.45, 0.15), (0.55, 0.25)]:
            i = len(runs) + 1
            model = dict(fit(d, i, width, margin), blend=blend, art=art, ocr=ocr)
            mat = scores(d, model)[v]
            pos, neg, _ = claims(mat, d.truth[v])
            t = calibrate(pos, neg)
            stats = metrics(mat, d.truth[v], t)
            row = dict(
                iteration=i,
                width=width,
                margin=margin,
                blend=blend,
                art=art,
                ocr=ocr,
                threshold=t,
                **stats,
            )
            runs.append(row)
            print(i, stats, flush=True)
            key = (stats["balanced"], stats["top1"], float(np.quantile(pos - neg, 0.1)))
            if best is None or key > best:
                best, selected = key, dict(model, threshold=t, iteration=i)
    np.savez(OUT / "selected.npz", **selected)
    (OUT / "validation.json").write_text(json.dumps(runs, indent=2) + "\n")
    return selected


def controls(d, mat):
    # Use the identical wrong claims chosen by the full model, including for controls.
    meta = np.log(np.array([[float(r[k]) for k in ("width", "height", "size")] for r in d.rows]))
    dist = np.linalg.norm(meta[d.q, None] - meta[d.ref][None, :], axis=2)
    same = d.camera[d.q, None] == d.camera[d.ref][None, :]
    result = {"metadata": d.reduce(same - dist)}
    for name, i in (("background", 2), ("border", 3), ("crop_resnet", 0)):
        result[name] = d.reduce(d.x[d.q, i] @ d.x[d.ref, i].T)
    result.update(local=d.art, ocr=d.text)
    _, _, wrong = claims(mat, d.truth)
    index = np.arange(len(mat))
    return {name: (values[index, d.truth], values[index, wrong]) for name, values in result.items()}


def audit(d, model, split, cutoffs=None):
    mat = scores(d, model)
    sel = d.split[d.q] == split
    val = d.split[d.q] == "val"
    report = metrics(mat[sel], d.truth[sel], model["threshold"])
    changed = scores(d, model, 1)
    pos, neg, bad = claims(mat, d.truth)
    index = np.arange(len(mat))
    replacement = np.column_stack([changed[index, d.truth], changed[index, bad]])[sel]
    original = np.column_stack([pos, neg])[sel]
    report["replacement_top1_stability"] = float(
        (changed.argmax(1)[sel] == mat.argmax(1)[sel]).mean()
    )
    report["replacement_claim_stability"] = float(
        ((replacement >= model["threshold"]) == (original >= model["threshold"])).mean()
    )
    nuisance = controls(d, mat)
    if cutoffs is None:
        cutoffs = {k: calibrate(p[val], n[val]) for k, (p, n) in nuisance.items()}
    report["controls_balanced"] = {
        k: float(((p[sel] >= cutoffs[k]).mean() + (n[sel] < cutoffs[k]).mean()) / 2)
        for k, (p, n) in nuisance.items()
    }
    report["controls_thresholds"] = cutoffs
    if split == "test":
        phone = sel & (d.camera[d.q] == UNSEEN)
        if phone.any():
            report["held_out_camera"] = metrics(mat[phone], d.truth[phone], model["threshold"])
    outcomes = [Counter(), Counter()]
    with (OUT / f"{split}_predictions.csv").open("w") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(
            [
                "uid",
                "product",
                "predicted",
                "wrong_claim",
                "match_score",
                "wrong_score",
                "match_decision",
                "wrong_decision",
            ]
        )
        for i in np.flatnonzero(sel):
            decisions = [assess(s, model["threshold"], d.localized[i]) for s in (pos[i], neg[i])]
            for counts, label in zip(outcomes, decisions):
                counts[label] += 1
            w.writerow(
                [
                    d.rows[d.q[i]]["uid"],
                    d.products[d.truth[i]],
                    d.products[mat[i].argmax()],
                    d.products[bad[i]],
                    pos[i],
                    neg[i],
                    *decisions,
                ]
            )
    report.update(matched=outcomes[0], mismatched=outcomes[1])
    report["three_way_correct_over_all"] = (
        outcomes[0]["Consistent"] + outcomes[1]["Suspicious"]
    ) / (2 * sel.sum())
    return report


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True, parents=True)
    d = load("mobile")
    model = select(d)
    test = audit(d, model, "test")
    print("Test", test, flush=True)
    ext = load("pharmassist")
    if {r["uid"] for r in ext.rows} & {r["uid"] for r in d.rows}:
        raise ValueError("External duplicate image")
    external = audit(ext, model, "external", test["controls_thresholds"])
    print("External", external)
    report = dict(
        selected=model["iteration"],
        train_images=int(((d.split == "train") & (d.camera != UNSEEN)).sum()),
        test=test,
        external=external,
    )
    (OUT / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (OUT / "manifest.csv").open("w") as stream:
        keys = ["uid", "source", "product", "split", "role", "camera"]
        w = csv.DictWriter(stream, keys, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in d.rows + ext.rows:
            w.writerow(dict(r, camera=r["camera"].rstrip("\x00")))


if __name__ == "__main__":
    main()
