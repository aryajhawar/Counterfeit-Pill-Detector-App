"""Train a lookalike comparator and choose its contribution using validation only."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from pill_recognition.models.pill_matcher_v11 import LookalikeMatcher, ranking_loss
from pill_recognition.training.train_pill_v10 import validation
from pill_recognition.training.v9_features import setup
from pill_recognition.training.v11_features import CHECKPOINT, DATA, density, evidence, examples, shortlist, upstream
from pill_recognition.training.v11_labels import REVIEW, reader, verified


def train_epoch(model, train, opt):
    model.train()
    total = 0.
    for idx in torch.randperm(len(train)).split(32):
        scores, faces = model(train[idx])
        loss = ranking_loss(scores, faces)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
        opt.step()
        total += len(idx) * loss.item()
    return total / len(train)


@torch.inference_mode()
def predict_scores(model, features):
    model.eval()
    return torch.cat([model(batch)[0] for batch in features.split(32)]).cpu().numpy()


def fuse(base, v10, learned, bias, blend, weight, penalty):
    # V10 has larger logits after adding two imprint similarities.
    return (1-blend)*base + blend*v10/2. + weight*learned - penalty*bias


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--annotations", type=Path, default=REVIEW)
    parser.add_argument("--allow-unreviewed-baseline", action="store_true",
                        help="Run without OCR adaptation when there are zero confirmed labels")
    parser.add_argument("--output", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    if min(args.epochs, args.workers) <= 0:
        parser.error("Epochs and workers must be positive")
    setup()
    torch.manual_seed(110)
    rows = verified(args.annotations)
    if not rows and not args.allow_unreviewed_baseline:
        parser.error("No confirmed imprints. Review training photos or opt into the baseline.")
    print("Additional human-reviewed lines:", len(rows))
    ocr = reader(rows)
    train, candidates = examples(args.workers)
    print(len(candidates), "training pairs,", candidates[:, 1:].size, "negative comparisons")
    x = evidence(train, candidates, ocr, args.workers)
    val, head, base, v10 = shortlist(DATA/"val_pairs.csv", args.workers)
    if set(val.query.ids) & set(train.query.ids):
        raise ValueError("Consumer identities overlap")
    ids = head[:, :base.shape[1]]
    bias = density(val.gallery.embeddings, ids)
    hits = ids == val.targets[:, None]
    valid = evidence(val, ids, ocr, args.workers)
    print("Validation before training:", validation(base, hits)[0], "verifier,",
          validation(v10, hits)[0], "V10")
    # Feature caches can skip upstream model construction. Reset RNG before fitting.
    torch.manual_seed(111)
    model = LookalikeMatcher()
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.035)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=.00012)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(depends=upstream(), verified_lines=len(rows), reader=ocr.cpu().state_dict(),
                    review_sha256=hashlib.sha256(args.annotations.read_bytes()).hexdigest())
    best = None
    for epoch in range(1, args.epochs+1):
        loss = train_epoch(model, x, opt)
        schedule.step()
        learned = predict_scores(model, valid)
        for blend in (0., .25, .5, .75, 1.):
            for weight in (.005, .01, .02, .04, .08):
                for penalty in (0., .2, .4, .8):
                    pred = fuse(base, v10, learned, bias, blend, weight, penalty)
                    key = validation(pred, hits)
                    if best is None or key > best:
                        best = key
                        mix = dict(blend=blend, weight=weight, penalty=penalty)
                        torch.save(dict(**metadata, model=model.state_dict(), epoch=epoch,
                                        mix=mix, val_correct=key[0]), args.output)
        print(f"Epoch {epoch} loss {loss:.4f}, best validation {best} mix {mix}", flush=True)
    print("Saved", args.output)


if __name__ == "__main__":
    main()
