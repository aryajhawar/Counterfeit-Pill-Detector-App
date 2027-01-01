"""Run the fixed 20-candidate mixed-view experiment with source-disjoint folds."""

import json
from itertools import product

import torch
import torch.nn.functional as F

from pill_recognition.models.mixed_view import (
    ENCODER,
    POLICIES,
    ROOT,
    TASK,
    WEIGHTS,
    MixedViewHead,
    backbone,
    cache,
    digest,
    transform,
)
from pill_recognition.scripts.prepare_mixed_view import (
    INVENTORY,
    REPORT,
    audit,
    read_rows,
    write_rows,
)

STEPS = 24
SEED = 71
DEV = {"study", "alfarsi", "green", "yabre"}
TEST = {
    "ortiz": "test",
    "dea": "agency",
    "fda": "agency",
    "jenkins": "exploratory",
    "cantest": "alerts",
    "queensland": "alerts",
    "victoria": "alerts",
}


def split(rows):
    dev = []
    held = []
    for row in rows:
        src = row["source"]
        if row["role"] == "exclude":
            continue
        if src in DEV and row["role"] == "development":
            dev.append(row)
        elif TEST.get(src) == row["role"]:
            held.append(row)
        else:
            raise ValueError(f"Unexpected assignment: {src}")
    return dev, held


def encode(net, rows, policy):
    images = []
    owners = []
    for i, r in enumerate(rows):
        for col in ("view_a", "view_b"):
            if r[col]:
                images.append(transform(ROOT / r[col], policy))
                owners.append(i)
    blocks = [cache(net, x) for x in torch.stack(images).split(12)]
    return tuple(torch.cat(col) for col in zip(*blocks)), torch.tensor(owners)


def labels(rows):
    values = {
        "counterfeit": 1.0,
        "authentic": 0.0,
        "agency_authentic": 0.0,
        "presumed_authentic": 0.0,
    }
    return torch.tensor([values[r["published_label"]] for r in rows])


def select(features, idx):
    tensors, owners = features
    remap = torch.full((int(owners.max()) + 1,), -1)
    remap[idx] = torch.arange(len(idx))
    keep = remap[owners] >= 0
    return tuple(t[keep] for t in tensors), remap[owners[keep]], len(idx)


def fit(rows, features, rank, include_study, omit=None):
    # Restrict tensors as well as labels to training sources.
    idx = [
        i
        for i, r in enumerate(rows)
        if r["source"] != omit and (include_study or r["source"] != "study")
    ]
    subset = [rows[i] for i in idx]
    x = select(features, idx)
    y = labels(subset)
    weights = torch.zeros_like(y)
    for src in sorted({r["source"] for r in subset}):
        group = torch.tensor([r["source"] == src for r in subset])
        for label in (0, 1):
            mask = group & (y == label)
            if not mask.any():
                raise ValueError("Each training source must contain both labels")
            weights[mask] = 1 / mask.sum()
    weights /= weights.sum()
    torch.manual_seed(SEED)
    model = MixedViewHead(rank)
    params = [dict(params=model.classifier.parameters(), lr=0.025)]
    if rank:
        params.append(dict(params=model.adapter.parameters(), lr=0.002))
    opt = torch.optim.AdamW(params, weight_decay=0.02)
    for _ in range(STEPS):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(*x), y, weight=weights, reduction="sum")
        loss.backward()
        opt.step()
    return model.eval()


def metrics(y, logits):
    pos = logits >= 0
    tp = int((pos & (y == 1)).sum())
    tn = int((~pos & (y == 0)).sum())
    p = int(y.sum())
    n = len(y) - p
    return dict(
        cases=len(y),
        tp=tp,
        tn=tn,
        fp=n - tn,
        fn=p - tp,
        accuracy=(tp + tn) / len(y),
        balanced_accuracy=0.5 * (tp / p + tn / n) if p * n else None,
    )


def validate(dev, features, rank, include_study):
    y = labels(dev)
    oof = torch.empty_like(y)
    folds = {}
    losses = []
    for source in sorted(DEV):
        idx = [i for i, r in enumerate(dev) if r["source"] == source]
        model = fit(dev, features, rank, include_study, omit=source)
        with torch.no_grad():
            oof[idx] = model(*select(features, idx))
        folds[source] = metrics(y[idx], oof[idx])["balanced_accuracy"]
        losses.append(float(F.binary_cross_entropy_with_logits(oof[idx], y[idx])))
    return dict(
        macro_ba=sum(folds.values()) / len(folds),
        macro_loss=sum(losses) / len(losses),
        correct=int(((oof >= 0) == y).sum()),
        **folds,
    ), oof


@torch.no_grad()
def evaluate(head, net, held, policy):
    tensors, owners = encode(net, held, policy)
    scores = head(tensors, owners, len(held))
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite score")
    result = {}
    for role in ("test", "agency", "alerts"):
        idx = [i for i, r in enumerate(held) if r["role"] == role]
        result[role] = metrics(labels([held[i] for i in idx]), scores[idx])
    return scores, result


def predictions(rows, scores):
    return [
        dict(
            example=r["example"],
            source=r["source"],
            role=r["role"],
            published_label=r["published_label"],
            logit=float(s),
            flag=int(s >= 0),
        )
        for r, s in zip(rows, scores, strict=True)
    ]


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    rows = read_rows(INVENTORY)
    checked = [r.copy() for r in rows]
    audit(checked)
    if checked != rows:
        raise ValueError("Pixels changed since preparation")
    dev, held = split(rows)
    net = backbone()
    trials = []
    best = None
    for policy in POLICIES:
        x = encode(net, dev, policy)
        for rank, include in product((0, 4), (False, True)):
            scores, oof = validate(dev, x, rank, include)
            record = dict(
                trial=len(trials) + 1, policy=policy, rank=rank, include_study=include, **scores
            )
            trials.append(record)
            print(record["trial"], policy, rank, include, scores["macro_ba"], flush=True)
            key = (-scores["macro_ba"], scores["macro_loss"], record["trial"])
            if best is None or key < best[0]:
                best = key, record, oof
    _, winner, oof = best
    write_rows(REPORT / "trials.csv", trials)
    write_rows(REPORT / "validation.csv", predictions(dev, oof))

    def final(policy):
        return fit(dev, encode(net, dev, policy), winner["rank"], winner["include_study"])

    head = final(winner["policy"])
    state = dict(
        task=TASK,
        encoder_sha256=digest(ENCODER),
        inventory_sha256=digest(INVENTORY),
        rank=winner["rank"],
        policy=winner["policy"],
        trial=winner["trial"],
    )
    torch.save(dict(**state, head=head.state_dict()), WEIGHTS)
    scores, results = evaluate(head, net, held, winner["policy"])
    mask_scores, control = evaluate(final("mask"), net, held, "mask")
    pred = predictions(held, scores)
    for r, s in zip(pred, mask_scores, strict=True):
        r["mask_logit"] = float(s)
    write_rows(REPORT / "predictions.csv", pred)
    report = dict(
        **state,
        seed=SEED,
        steps=STEPS,
        development=len(dev),
        fitted=sum(winner["include_study"] or r["source"] != "study" for r in dev),
        validation=winner,
        held_out=results,
        mask_only=control,
    )
    (REPORT / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report)


if __name__ == "__main__":
    main()
