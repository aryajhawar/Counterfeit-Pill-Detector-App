"""Train the V10 stroke matcher and select its blend on validation only."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from pill_recognition.models.pill_matcher_v7 import assignments
from pill_recognition.models.pill_matcher_v10 import StrokeMatcher, objective, prior_scores
from pill_recognition.training.v10_features import DATA, CHECKPOINT, prepare, dependencies


def train_epoch(model, evidence, visual, optimizer):
    total = 0.
    model.train()
    for idx in torch.randperm(len(evidence)).split(32):
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model(evidence[idx]), visual[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
        optimizer.step()
        total += len(idx) * loss.item()
    return total / len(evidence)


@torch.no_grad()
def score(model, evidence, visual):
    model.eval()
    logits = torch.cat([model(batch) for batch in evidence.split(32)])
    # Choose a coherent assignment with the help of visual appearance, then
    # return only the imprint contribution to avoid double counting the encoder.
    assignments_with_text = assignments(logits + 12 * visual).amax(-1)
    return (assignments_with_text - 12 * assignments(visual).amax(-1)).numpy()


def support(evidence, visual):
    """Peak character agreement averaged over both readers, respecting side assignment."""
    peaks = evidence[..., 0].mean(-1)
    return (assignments(visual + peaks).amax(-1) - assignments(visual).amax(-1)).numpy()


def combine(base, scores, peaks, learned, blend, strength, weight):
    return base + blend * (scores - base) + strength * peaks + weight * learned


def validation(scores, hits):
    eligible = hits.any(1)
    if not eligible.any():
        raise ValueError("No validation IDs in the shortlist")
    correct = int(hits[np.arange(len(scores)), scores.argmax(1)].sum())
    loss = F.cross_entropy(torch.from_numpy(scores[eligible])*20,
                           torch.from_numpy(hits[eligible].argmax(1))).item()
    return correct, -loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    if min(args.epochs, args.workers) < 1:
        parser.error("Epochs and workers must be positive")
    torch.manual_seed(410)
    train, _, evidence, visual, _, _ = prepare(None, args.workers)
    print("Training on", len(train.targets), "pairs", flush=True)
    val, head, e, v, s, margin = prepare(DATA/"val_pairs.csv", args.workers)
    if set(train.query.ids) & set(val.query.ids):
        raise ValueError("Consumer identities overlap")
    base = prior_scores(s, margin)
    hits = head[:, :s.shape[1]] == val.targets[:, None]
    print("Baseline validation", validation(base, hits))
    model = StrokeMatcher()
    model.calibrate(evidence)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.03)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=.00015)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    peaks = support(e, v)
    depends = dependencies()
    best = None
    for epoch in range(1, args.epochs+1):
        loss = train_epoch(model, evidence, visual, opt)
        schedule.step()
        extra = score(model, e, v)
        for blend in (0., .25, .5, .75):
            for strength in (0., .4, .8, 1.6):
                for weight in (.005, .01, .02, .04):
                    mix = dict(blend=blend, strength=strength, weight=weight)
                    key = validation(combine(base, s, peaks, extra, **mix), hits)
                    if best is None or key > best:
                        best, best_mix = key, mix
                        torch.save(dict(model=model.state_dict(), mix=mix, epoch=epoch,
                                        val_correct=key[0], depends=depends), args.output)
        print(f"Epoch {epoch}: loss {loss:.4f}, best {best} mix {best_mix}", flush=True)
    print("Saved", args.output)


if __name__ == "__main__":
    main()
