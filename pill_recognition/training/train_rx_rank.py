"""Fit twenty two-view ranking heads and select by validation top-1, then MRR."""

import csv
import hashlib
import json
import shutil

import numpy as np
import torch
from torch.nn import functional as F

from pill_recognition.models.rx_match import PairHead
from pill_recognition.training.rx_rank import CACHE, OUT
from pill_recognition.training.v12_features import CHECKPOINT


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit(train, width, seed):
    torch.manual_seed(seed)
    x = torch.tensor(train["x"])
    mean = x.mean((0, 1))
    std = x.std((0, 1)).clamp(min=0.001)
    x = ((x - mean) / std).clamp(-6, 6)
    model = PairHead(x.shape[-1], width)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.008 if width else 0.024, weight_decay=0.05
    )
    y = torch.zeros(len(x), dtype=torch.long)
    for epoch in range(25):
        for idx in torch.randperm(len(x)).split(64):
            loss = F.cross_entropy(model(x[idx]), y[idx], label_smoothing=0.02)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return dict(
        width=width,
        mean=mean.tolist(),
        std=std.tolist(),
        state={k: v.tolist() for k, v in model.state_dict().items()},
    )


@torch.inference_mode()
def score(x, prior, params):
    model = PairHead(x.shape[-1], params["width"])
    model.load_state_dict({k: torch.tensor(v) for k, v in params["state"].items()})
    x = (torch.tensor(x) - torch.tensor(params["mean"])) / torch.tensor(params["std"])
    return prior + params["mix"] * model.eval()(x.clamp(-6, 6)).numpy()


def evaluate(data, pred, path=None):
    names = np.take_along_axis(data["names"], np.argsort(-pred, axis=1, kind="stable"), axis=1)
    hits = names == data["labels"][:, None]
    if path:
        with path.open("w") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["expected", *[f"rank{i + 1}" for i in range(5)]])
            w.writerows([k, *row[:5]] for k, row in zip(data["labels"], names))
    return dict(
        correct=int(hits[:, 0].sum()),
        n=len(hits),
        top1=float(hits[:, 0].mean()),
        top5=float(hits[:, :5].any(1).mean()),
        shortlist=int(hits.any(1).sum()),
        mrr=float((hits / np.arange(1, hits.shape[1] + 1)).sum() / len(hits)),
    )


def main():
    from pill_recognition.training.anomaly_data import check_splits

    check_splits()
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    train, val = [dict(np.load(CACHE / f"{s}.npz")) for s in ("train", "val")]
    if set(train["labels"]) & set(val["labels"]) or not np.all(
        train["labels"] == train["names"][:, 0]
    ):
        raise ValueError("Product overlap or invalid training labels")
    best = None
    runs = []
    for width in (0, 16, 32, 64):
        for mix in (0.005, 0.02, 0.05, 0.12, 0.25):
            i = len(runs) + 1
            model = dict(fit(train, width, 1000 + i), mix=mix, iteration=i)
            result = evaluate(val, score(val["x"], val["scores"], model))
            runs.append(dict(iteration=i, width=width, mix=mix, **result))
            key = (result["correct"], result["mrr"])
            if best is None or key > best:
                best, selected = key, model
            print(i, result["correct"], flush=True)
    selected.update(v12=digest(CHECKPOINT), gallery=digest(CACHE / "gallery.npz"))
    (OUT / "selected.json").write_text(json.dumps(selected) + "\n")
    test = dict(np.load(CACHE / "test.npz"))
    if (set(train["labels"]) | set(val["labels"])) & set(test["labels"]):
        raise ValueError("Test product overlap")
    pred = score(test["x"], test["scores"], selected)
    report = dict(
        iterations=runs,
        selected=selected["iteration"],
        v12_val=evaluate(val, val["scores"]),
        v12_test=evaluate(test, test["scores"]),
        test=evaluate(test, pred, OUT / "predictions.csv"),
    )
    print(report["selected"], report["v12_test"], report["test"])
    (OUT / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    shutil.copyfile(CACHE / "matches.csv", OUT / "matches.csv")


if __name__ == "__main__":
    main()
