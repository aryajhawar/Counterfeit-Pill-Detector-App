"""Train V12 on consumer and reference lookalikes and select on validation only."""
import argparse
from pathlib import Path

import torch

from pill_recognition.models.pill_matcher_v12 import PrintMatcher, extend, loss, paired
from pill_recognition.training.train_pill_v10 import validation
from pill_recognition.training.v12_features import CHECKPOINT, training_inputs, dependencies


@torch.inference_mode()
def predict(model, inputs):
    model.eval()
    prints, colors = zip(*(model(batch) for batch in inputs.split(16)))
    return torch.cat(prints), torch.cat(colors)


def mix(prior, printed, color, points, weight, chroma, geometry):
    # Require multiple mutually consistent strokes before overriding earlier evidence.
    support = (points[..., 0] - 1.).clamp_min(0).sqrt()
    correction = weight * paired(printed + chroma * color) + geometry * paired(support)
    return extend(prior, printed.shape[1]) + correction.numpy()


def train_epoch(model, training, opt):
    model.train()
    total = 0.
    for idx in torch.randperm(len(training)).split(24):
        opt.zero_grad(set_to_none=True)
        objective = loss(*model(training[idx]))
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
        opt.step()
        total += len(idx)*objective.item()
    return total / len(training)


def fit(training, valid, points, hits, prior, epochs, output):
    torch.manual_seed(120)
    model = PrintMatcher()
    model.calibrate(training)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.03)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.00015)
    print("Training groups", len(training), "V11 validation", validation(extend(prior, hits.shape[1]), hits))
    output.parent.mkdir(exist_ok=True, parents=True)
    deps = dependencies()
    best = None
    for epoch in range(1, epochs+1):
        train_loss = train_epoch(model, training, opt)
        schedule.step()
        prints, colors = predict(model, valid)
        for weight in (.005, .01, .02, .04, .08):
            for chroma in (0., .5, 1., 2.):
                for geometry in (0., .1, .2, .4):
                    pred = mix(prior, prints, colors, points, weight, chroma, geometry)
                    key = validation(pred, hits)
                    if best is None or key > best:
                        best = key
                        params = dict(weight=weight, chroma=chroma, geometry=geometry)
                        torch.save(dict(model=model.state_dict(), mix=params, depends=deps,
                                        val_correct=best[0], epoch=epoch), output)
        print(f"Epoch {epoch} loss {train_loss:.4f}, best {best} mix {params}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    if min(args.epochs, args.workers) < 1:
        parser.error("Epochs and workers must be positive")
    fit(*training_inputs(args.workers), args.epochs, args.output)


if __name__ == "__main__":
    main()
