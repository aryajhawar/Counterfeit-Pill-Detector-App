"""Select one of twenty print heads on held-out mobile products."""

import csv
import json
from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional as F

from package_analysis.models.print_head import PrintHead, kind_ids, predict
from package_analysis.training.print_audit.annotations import KINDS, OUT, WORK


def load():
    with (WORK / "examples.csv").open() as f:
        rows = list(csv.DictReader(f))
    x = np.load(WORK / "features.npy")
    if x.shape != (len(rows), 36) or not np.isfinite(x).all():
        raise ValueError("Invalid feature cache")
    seen = {}
    for r in rows:
        for k in (r["uid"], r["product"].split("-")[0].lower()):
            if seen.setdefault(k, r["split"]) != r["split"]:
                raise ValueError("Cross-split image or product")
    return rows, x


def subset(rows, x, split):
    idx = [i for i, r in enumerate(rows) if r["split"] == split]
    return [rows[i] for i in idx], x[idx]


def fit(rows, x, i, width, specialized, original_weight):
    torch.manual_seed(3100 + i)
    net = PrintHead(width, specialized)
    kinds = kind_ids(rows)
    x = torch.tensor(x, dtype=torch.float32)
    mean = x.mean(0)
    std = x.std(0).clamp(min=0.005)
    x = ((x - mean) / std).clamp(-6, 6)
    y = torch.tensor([float(r["case"] == "altered") for r in rows])
    weights = torch.tensor([original_weight if r["case"] == "original" else 1.0 for r in rows])
    for k in range(len(KINDS)):
        for label in (0, 1):
            mask = (kinds == k) & (y == label)
            if not mask.any():
                raise ValueError("Empty field group")
            weights[mask] *= len(x) / (2 * len(KINDS) * weights[mask].sum())
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.007 if width else 0.025, weight_decay=0.04)
    for _ in range(36):
        for idx in torch.randperm(len(x)).split(128):
            loss = F.binary_cross_entropy_with_logits(
                net(x[idx], kinds[idx]), y[idx], weight=weights[idx]
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return dict(
        width=width,
        specialized=specialized,
        original_weight=original_weight,
        iteration=i,
        mean=mean.tolist(),
        std=std.tolist(),
        weights={k: v.tolist() for k, v in net.state_dict().items()},
    )


def package_scores(rows, scores):
    packages = defaultdict(list)
    for r, p in zip(rows, scores):
        if r["case"] == "original":
            packages[r["uid"]].append(p)
    return np.array([max(v) for v in packages.values()])


def calibrate(rows, scores):
    """Smallest cutoff above the top allowed 5% of untouched photos and sham patches."""
    normal = package_scores(rows, scores)
    shams = [s for r, s in zip(rows, scores) if r["case"] == "control"]

    def cutoff(values):
        v = sorted(values, reverse=True)
        return float(v[int(0.05 * len(v))])

    return max(cutoff(normal), cutoff(shams))


def summarize(rows, scores, threshold):
    stats = {}
    for k in KINDS:
        sub = [(r, p) for r, p in zip(rows, scores) if r["kind"] == k]
        totals = {}
        for name in ("original", "control", "altered"):
            flags = [p > threshold for r, p in sub if r["case"] == name]
            totals[name] = dict(n=len(flags), flagged=int(sum(flags)))
        stats[k] = totals
    original = package_scores(rows, scores)
    positive = [p for r, p in zip(rows, scores) if r["case"] == "altered"]
    negative = [p for r, p in zip(rows, scores) if r["case"] == "control"]
    if len(positive) != len(negative):
        raise ValueError("Unpaired challenges")
    result = dict(
        fields=stats,
        original_photos=len(original),
        photos_flagged=int((original > threshold).sum()),
        pairs=len(positive),
    )
    if positive:
        tpr = float((np.array(positive) > threshold).mean())
        fpr = float((np.array(negative) > threshold).mean())
        result.update(sensitivity=tpr, sham_false_alarm=fpr, balanced=(tpr + 1 - fpr) / 2)
    return result


def select(train, valid):
    torch.set_num_threads(2)
    runs = []
    best = None
    for width in (0, 12, 24, 48, 96):
        for specialized in (False, True):
            for weight in (0.5, 2.0):
                i = len(runs) + 1
                model = fit(*train, i, width, specialized, weight)
                s = predict(*valid, model)
                t = calibrate(valid[0], s)
                metrics = summarize(valid[0], s, t)
                rates = [
                    f["altered"]["flagged"] / f["altered"]["n"] for f in metrics["fields"].values()
                ]
                key = (
                    float(np.mean(rates)),
                    min(rates),
                    metrics["balanced"],
                    -metrics["photos_flagged"],
                )
                row = dict(
                    iteration=i,
                    width=width,
                    specialized=specialized,
                    original_weight=weight,
                    threshold=t,
                    macro_sensitivity=key[0],
                    **metrics,
                )
                runs.append(row)
                if best is None or key > best:
                    best = key
                    chosen = dict(model, threshold=t)
                print(i, round(key[0], 4), metrics["photos_flagged"], flush=True)
    return runs, chosen


def main():
    rows, x = load()
    runs, chosen = select(subset(rows, x, "train"), subset(rows, x, "val"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "validation.json").write_text(json.dumps(runs, indent=2, allow_nan=False) + "\n")
    (OUT / "selected.json").write_text(json.dumps(chosen, allow_nan=False) + "\n")
    print("Selected", chosen["iteration"])


if __name__ == "__main__":
    main()
