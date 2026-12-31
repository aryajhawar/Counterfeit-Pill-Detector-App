"""Twenty contrastive CNN projection trials, chosen on mobile validation queries only."""

import json

import numpy as np
import torch
from torch.nn import functional as F

from package_analysis.models.pack_match import LocalIndex, match_local, predict
from package_analysis.training.generalization.data import REPORT, WORK, rows_for
from package_analysis.training.train_verification import (
    UNSEEN,
    calibrate,
    claims,
    metrics,
)


def get(row, variant=None):
    path = WORK / (variant or row["source"]) / (row["uid"] + ".npz")
    with np.load(path) as f:
        return f["x"], (f["xy"], f["desc"])


def read(rows, variant=None):
    x, points = zip(*(get(r, variant) for r in rows))
    return np.stack(x), points


def device():
    return (
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


class Enrolled:
    def __init__(self, rows):
        if not rows or any(r["role"] != "ref" for r in rows):
            raise ValueError("Only enroll labeled reference photographs")
        self.labels = np.array([r["product"] for r in rows])
        self.products = np.unique(self.labels)
        self.r, refs = read(rows)
        self.index = LocalIndex(refs, device())

    def compare(self, x, points):
        return match_local(x, self.r, self.labels, self.products, points, self.index)

    def predict(self, x, local, model):
        return predict(x, self.r, self.labels, self.products, local, model)


def partition(source, split, expanded=False):
    rows = rows_for(source)
    refs = [r for r in rows if r["role"] == "ref"]
    if expanded:
        if source != "pharmassist":
            raise ValueError("Only Pharmassist supports more enrollment photos")
        refs += rows_for("extra")
    q = [r for r in rows if r["role"] == "query" and r["split"] == split]
    if not q or len({r["uid"] for r in q + refs}) != len(q) + len(refs):
        raise ValueError("Invalid split or query overlap")
    return q, refs


def training():
    rows = rows_for("mobile")
    if any(
        len({r["split"] for r in rows if r["product"] == k}) != 1
        for k in {r["product"] for r in rows}
    ):
        raise ValueError("Product overlap")
    train = [r for r in rows if r["split"] == "train" and r["camera"].rstrip("\x00") != UNSEEN]
    x = torch.tensor(np.stack([get(r)[0][:512] for r in train]))
    labels = torch.tensor(np.unique([r["product"] for r in train], return_inverse=True)[1].ravel())
    q, refs = partition("mobile", "val")
    gallery = Enrolled(refs)
    truth = np.searchsorted(gallery.products, [r["product"] for r in q])
    views = []
    for variant in (None, "hard"):
        features, points = read(q, variant)
        views.append((features, gallery.compare(features, points)))
    return x, labels, gallery, truth, views


def fit(x, y, seed, width, margin):
    torch.manual_seed(seed)
    mean = x.mean(0)
    same = y[:, None] == y[None, :]
    if (same.sum(1) < 2).any():
        raise ValueError("Too few training views")
    ignore = ~same | torch.eye(len(x), dtype=torch.bool)
    proj = torch.nn.Linear(512, width, bias=False)
    optimizer = torch.optim.AdamW(proj.parameters(), lr=0.002, weight_decay=0.04)
    for _ in range(28):
        z = F.normalize(proj(F.dropout(x - mean, p=0.15)))
        cos = z @ z.T
        hardest = cos.masked_fill(ignore, 2).min(1).values
        impostor = cos.masked_fill(same, -2).max(1).values
        loss = F.relu(margin + impostor - hardest).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return dict(mean=mean.numpy(), projection=proj.weight.detach().numpy())


def configurations():
    for width, margin, cnn, blend in [
        (64, 0.15, 0.45, 0.3),
        (96, 0.25, 0.30, 0.4),
        (128, 0.3, 0.18, 0.25),
        (192, 0.35, 0.10, 0.15),
    ]:
        for art, scale, pool in [
            (0, 10, 0),
            (0.15, 8, 0.45),
            (0.30, 10, 0),
            (0.45, 6, 0.35),
            (0.55, 14, 0.20),
        ]:
            yield dict(
                width=width, margin=margin, cnn=cnn, blend=blend, art=art, scale=scale, pool=pool
            )


def train():
    torch.set_num_threads(2)
    REPORT.mkdir(exist_ok=True, parents=True)
    x, y, gallery, truth, views = training()
    best = None
    runs = []
    for i, config in enumerate(configurations(), 1):
        model = dict(fit(x, y, 4700 + i, config["width"], config["margin"]), **config, iteration=i)
        matrices = [gallery.predict(features, local, model)[0] for features, local in views]
        pos, neg, _ = claims(np.vstack(matrices), np.tile(truth, len(views)))
        threshold = calibrate(pos, neg)
        normal, hard = [metrics(m, truth, threshold) for m in matrices]
        key = (
            min(normal["top1"], hard["top1"]),
            normal["top1"] + hard["top1"],
            normal["balanced"] + hard["balanced"],
            float(np.quantile(pos - neg, 0.1)),
        )
        if best is None or key > best:
            best = key
            selected = dict(model, threshold=threshold)
        runs.append(
            dict(
                iteration=i,
                **config,
                threshold=threshold,
                clean=normal,
                stress=hard,
                margin_p10=key[-1],
            )
        )
        print(i, normal["correct"], hard["correct"], round(key[2] / 2, 4), flush=True)
    np.savez(REPORT / "selected.npz", **selected)
    (REPORT / "validation.json").write_text(json.dumps(runs, indent=2, allow_nan=False) + "\n")
    print(len(x), "images. Selected", selected["iteration"], best)


if __name__ == "__main__":
    train()
