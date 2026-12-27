"""Train the V7 imprint verifier on mined negatives. No test split is loaded."""
import argparse
import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F

from pill_recognition.models.pill_matcher_v7 import PillMatcherV7, assignments, rank_loss, v6_prior
from pill_recognition.training.v7_features import DATA, ENCODER, WEIGHTS, Images, Comparisons, unpaired_data

CHECKPOINT = WEIGHTS / "pill_matcher_v7.pth"
SHORTLIST = 12


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else
                        "mps" if torch.backends.mps.is_available() else "cpu")


@torch.inference_mode()
def predict(model, comparisons, device, batch=16):
    model.eval()
    outputs = []
    for features, patches in zip(comparisons.features.split(batch), comparisons.patches.split(batch)):
        visual, context = model(features.to(device), patches.to(device))
        outputs.append((visual + context).cpu())
    return torch.cat(outputs)


def validation(comparisons, correction, weight):
    logits = assignments(v6_prior(comparisons.features) + weight * correction).amax(-1)
    order = comparisons.rerank(logits)
    ranks = comparisons.ranks(order)
    # For the tie-break loss only, omit queries whose target missed the shortlist.
    hits = comparisons.candidates == comparisons.targets[:, None]
    valid = hits.any(1)
    if not valid.any():
        return (0, 0, float("-inf"))
    loss = F.cross_entropy(30 * logits[valid], torch.from_numpy(hits[valid].argmax(1)))
    return (int((ranks == 1).sum()), int((ranks <= 5).sum()), -loss.item())


def train_epoch(model, optimizer, data, device, batch_size, singles=None):
    model.train()
    total = 0.
    batches = torch.randperm(len(data.targets)).split(batch_size)
    if singles is not None:
        side_batches = torch.randperm(len(singles[0])).tensor_split(len(batches))
    for step, indices in enumerate(batches):
        features = data.features[indices].to(device)
        patches = data.patches[indices].to(device)
        optimizer.zero_grad(set_to_none=True)
        visual, context = model(features, patches)
        loss = rank_loss(features, visual, context)
        if singles is not None and len(side_batches[step]):
            side = side_batches[step]
            x, p = [arr[side].to(device) for arr in singles]
            visual, context = model(x, p)
            target = torch.zeros(len(side), dtype=torch.long, device=device)
            loss = loss + .3 * F.cross_entropy(visual + context, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        total += loss.detach().item() * len(indices)
    return total / len(data.targets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gallery-csv", type=Path, default=DATA / "reference_gallery.csv")
    parser.add_argument("--train-pairs-csv", type=Path, default=DATA / "train_pairs.csv")
    parser.add_argument("--val-pairs-csv", type=Path, default=DATA / "val_pairs.csv")
    parser.add_argument("--unpaired-csv", type=Path, help="Add auxiliary single-side training")
    parser.add_argument("--augmentation", choices=["none", "light", "strong"], default="none")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=CHECKPOINT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.workers, args.batch_size) <= 0:
        parser.error("Epochs, workers and batch size must be positive")
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    device = get_device()
    gallery = Images(args.gallery_csv, gallery=True)
    train = Images(args.train_pairs_csv)
    val = Images(args.val_pairs_csv)
    if set(train.ids) & set(val.ids):
        raise ValueError("Consumer identities overlap between training and validation")
    print(f"Device {device}, training {len(train.ids)}, validation {len(val.ids)}, gallery {len(gallery.ids)}")
    data = Comparisons(train, gallery, 5, args.workers, training=True)
    valid = Comparisons(val, gallery, SHORTLIST, args.workers)
    singles = (unpaired_data(args.unpaired_csv, gallery, val, args.workers)
               if args.unpaired_csv else None)
    model = PillMatcherV7(args.augmentation)
    model.calibrate(data.features)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.0002)
    baseline = validation(valid, 0, 0)
    print("V6 prior on validation:", baseline[:2])
    best = None
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, optimizer, data, device, args.batch_size, singles)
        scheduler.step()
        correction = predict(model, valid, device)
        stats, weight = max((validation(valid, correction, w), w) for w in (.015, .03, .06, .12))
        print(f"Epoch {epoch} loss {loss:.4f} weight {weight} "
              f"validation Top-1 {100*stats[0]/len(val.ids):.2f}% Top-5 {100*stats[1]/len(val.ids):.2f}%")
        if best is None or stats > best:
            best = stats
            args.output.parent.mkdir(exist_ok=True, parents=True)
            torch.save({"model": model.state_dict(), "weight": weight, "epoch": epoch,
                        "seed": args.seed, "augmentation": args.augmentation,
                        "unpaired": singles is not None, "shortlist": SHORTLIST, "val_hits": stats[:2],
                        "encoder_sha256": hashlib.sha256(ENCODER.read_bytes()).hexdigest()},
                       args.output)
    print(f"Best validation {best[:2]} of {len(val.ids)}, saved {args.output}")


if __name__ == "__main__":
    main()
