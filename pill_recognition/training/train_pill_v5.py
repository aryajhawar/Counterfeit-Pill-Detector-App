from pathlib import Path
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from pill_recognition.data.pill_dataset import (
    CatalogMatchDataset,
    PillDataset,
    PairedPillDataset,
    image_transform
)

from pill_recognition.models.multihead_model import MultiHeadPillCNN
from pill_recognition.models.multihead_loss import multihead_loss


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

WEIGHTS_DIR = PROJECT_ROOT / "weights"

WEIGHTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


torch.manual_seed(42)


device = torch.device(
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)


BATCH_SIZE = 16
EPOCHS = 5

BACKBONE_LR = 0.00001
HEAD_LR = 0.001


# =========================================
# VALIDATION FUNCTION
# =========================================

@torch.no_grad()
def evaluate(model, gallery_loader, val_loader):

    model.eval()

    reference_lookup = {}


    for batch in tqdm(
        gallery_loader,
        desc="Building reference gallery"
    ):

        features = model.encoder.encode(
            batch["image"].to(device)
        )

        features = F.normalize(
            features,
            dim=1
        ).cpu()

        for index, pill_id in enumerate(
            batch["pilltype_id"]
        ):

            key = (
                pill_id,
                bool(batch["is_front"][index])
            )

            reference_lookup[key] = features[index]


    gallery_ids = sorted({
        pill_id
        for pill_id, side in reference_lookup
    })


    reference_front = torch.stack([
        reference_lookup[(pill_id, True)]
        for pill_id in gallery_ids
    ])

    reference_back = torch.stack([
        reference_lookup[(pill_id, False)]
        for pill_id in gallery_ids
    ])


    gallery_index = {
        pill_id: index
        for index, pill_id in enumerate(gallery_ids)
    }


    top1 = 0
    top5 = 0

    epill_top1 = 0
    epill_top5 = 0

    total = 0


    for batch in tqdm(
        val_loader,
        desc="Validating model"
    ):

        front = model.encoder.encode(
            batch["front_image"].to(device)
        )

        back = model.encoder.encode(
            batch["back_image"].to(device)
        )

        front = F.normalize(
            front,
            dim=1
        ).cpu()

        back = F.normalize(
            back,
            dim=1
        ).cpu()


        ff = front @ reference_front.T

        fb = front @ reference_back.T

        bf = back @ reference_front.T

        bb = back @ reference_back.T


        # One-to-one front/back matching

        aligned = (ff + bb) / 2

        swapped = (fb + bf) / 2

        scores = torch.maximum(
            aligned,
            swapped
        )


        # Original ePillID-style aggregation

        epill_scores = (

            torch.maximum(ff, fb)

            +

            torch.maximum(bf, bb)

        ) / 2


        targets = torch.tensor([
            gallery_index[pill_id]
            for pill_id in batch["pilltype_id"]
        ])


        predictions = scores.topk(
            k=5,
            dim=1
        ).indices

        epill_predictions = epill_scores.topk(
            k=5,
            dim=1
        ).indices


        top1 += (
            predictions[:, 0] == targets
        ).sum().item()

        top5 += (
            predictions == targets.unsqueeze(1)
        ).any(dim=1).sum().item()


        epill_top1 += (
            epill_predictions[:, 0] == targets
        ).sum().item()

        epill_top5 += (
            epill_predictions == targets.unsqueeze(1)
        ).any(dim=1).sum().item()


        total += len(targets)


    return {
        "top1": 100 * top1 / total,
        "top5": 100 * top5 / total,
        "epill_top1": 100 * epill_top1 / total,
        "epill_top5": 100 * epill_top5 / total
    }


# =========================================
# TRAINING
# =========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--gallery-csv",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--val-pairs-csv",
        type=Path,
        required=True
    )

    args = parser.parse_args()


    train_dataset = CatalogMatchDataset(
        consumer_csv=DATA_DIR / "train.csv",
        reference_csv=args.gallery_csv
    )

    print("\n=== V5 DATASET CHECK ===")

    print(
        "Consumer sample keys:",
        train_dataset[0].keys()
    )

    print(
        "Reference sample keys:",
        train_dataset[
            train_dataset.num_consumers
        ].keys()
    )


    gallery_dataset = PillDataset(
        args.gallery_csv,
        image_transform
    )


    val_dataset = PairedPillDataset(
        args.val_pairs_csv,
        image_transform
    )


    gallery_loader = DataLoader(
        gallery_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )


    # Create numerical pill identity labels

    pill_ids = sorted(
        train_dataset.reference_dataset.df[
            "pilltype_id"
        ].unique()
    )

    pill_to_index = {
        pill_id: index
        for index, pill_id in enumerate(pill_ids)
    }

    num_classes = len(pill_ids) * 2


    print("Computing device:", device)

    print("Pill identities:", len(pill_ids))

    print("Appearance classes:", num_classes)

    print("Validation pairs:", len(val_dataset))


    model = MultiHeadPillCNN(
        num_classes=num_classes
    )


    model.encoder.load_state_dict(
        torch.load(
            WEIGHTS_DIR / "pill_cnn_metric_v4.pth",
            map_location="cpu",
            weights_only=True
        )
    )

    model = model.to(device)

    print("Loaded V4 encoder weights")


    # Freeze all encoder parameters initially

    for parameter in model.encoder.parameters():

        parameter.requires_grad = False


    optimizer = torch.optim.Adam([

        {
            "params": (
                model.encoder.backbone.layer4.parameters()
            ),
            "lr": BACKBONE_LR
        },

        {
            "params": model.classifier.parameters(),
            "lr": HEAD_LR
        },

        {
            "params": model.arcface.parameters(),
            "lr": HEAD_LR
        }

    ])


    # Measure V4 with the same validation function
    # before any V5 training takes place

    baseline = evaluate(
        model,
        gallery_loader,
        val_loader
    )

    print("\n=== V4 BASELINE ===")

    print(baseline)


    reference_order = torch.randperm(
        train_dataset.num_references
    ).tolist()


    best_result = (-1.0, -1.0)


    for epoch in range(EPOCHS):

        model.train()


        # First epoch: train the new heads only.
        # Remaining epochs: fine-tune layer4 too.

        if epoch > 0:

            for parameter in (
                model.encoder.backbone.layer4.parameters()
            ):

                parameter.requires_grad = True


        for module in model.modules():

            if isinstance(module, nn.BatchNorm2d):

                module.eval()


        consumer_indices = list(
            range(train_dataset.num_consumers)
        )

        reference_indices = [

            train_dataset.num_consumers + i

            for i in reference_order[
                epoch::EPOCHS
            ]

        ]

        epoch_dataset = Subset(
            train_dataset,
            consumer_indices + reference_indices
        )


        train_loader = DataLoader(
            epoch_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0
        )


        totals = {
            "loss": 0.0,
            "classification": 0.0,
            "arcface": 0.0,
            "contrastive": 0.0,
            "triplet": 0.0
        }

        total_samples = 0


        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{EPOCHS}"
        )


        for batch in progress:

            consumer_images = batch[
                "consumer_image"
            ].to(device)

            reference_images = batch[
                "reference_image"
            ].to(device)


            pill_labels = torch.tensor(
                [
                    pill_to_index[pill_id]
                    for pill_id in batch["pilltype_id"]
                ],
                dtype=torch.long,
                device=device
            )


            is_front = batch[
                "is_front"
            ].to(device)


            # Front = even label
            # Back = odd label

            appearance_labels = (

                2 * pill_labels

                + (~is_front.bool()).long()

            )


            optimizer.zero_grad()


            consumer_outputs = model(
                consumer_images,
                appearance_labels
            )

            reference_outputs = model(
                reference_images,
                appearance_labels
            )


            losses = multihead_loss(
                consumer_outputs,
                reference_outputs,
                appearance_labels,
                pill_labels
            )


            losses["loss"].backward()

            optimizer.step()


            batch_size = len(pill_labels)

            for key in totals:

                totals[key] += (
                    losses[key].item()
                    * batch_size
                )

            total_samples += batch_size


            progress.set_postfix(
                loss=f"{losses['loss'].item():.4f}"
            )


        print(
            f"\n=== EPOCH {epoch + 1} LOSSES ==="
        )

        for key, value in totals.items():

            print(
                f"{key}: "
                f"{value / total_samples:.4f}"
            )


        # =================================
        # VALIDATION
        # =================================

        results = evaluate(
            model,
            gallery_loader,
            val_loader
        )


        print("\n=== VALIDATION RESULTS ===")

        print(
            f"Top-1: {results['top1']:.2f}%"
        )

        print(
            f"Top-5: {results['top5']:.2f}%"
        )

        print(
            "ePillID Top-1: "
            f"{results['epill_top1']:.2f}%"
        )

        print(
            "ePillID Top-5: "
            f"{results['epill_top5']:.2f}%"
        )


        # Prioritize Top-1 accuracy.
        # Use Top-5 to break ties.

        current_result = (
            results["top1"],
            results["top5"]
        )


        if current_result > best_result:

            best_result = current_result


            # Save encoder for our existing
            # evaluation and inference scripts

            torch.save(
                model.encoder.state_dict(),
                WEIGHTS_DIR /
                "pill_cnn_metric_v5.pth"
            )


            # Save full multi-head model separately

            torch.save(
                {
                    "model_state_dict": (
                        model.state_dict()
                    ),
                    "pill_to_index": pill_to_index,
                    "epoch": epoch + 1,
                    "validation_results": results
                },
                WEIGHTS_DIR /
                "pill_cnn_multihead_v5_full.pth"
            )


            print("New best V5 checkpoint saved!")


    print("\nTraining complete!")

    print(
        f"Best Top-1: {best_result[0]:.2f}%"
    )

    print(
        f"Best Top-5: {best_result[1]:.2f}%"
    )


if __name__ == "__main__":

    main()