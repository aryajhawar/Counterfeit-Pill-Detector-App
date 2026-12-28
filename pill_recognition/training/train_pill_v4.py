from pathlib import Path
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from pill_recognition.data.pill_dataset import CatalogMatchDataset

from pill_recognition.models.pill_cnn import PillCNN


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

WEIGHTS_DIR = PROJECT_ROOT / "weights"

WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)


torch.manual_seed(42)


device = torch.device(
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)


BATCH_SIZE = 16
LEARNING_RATE = 0.00003
EPOCHS = 5
TEMPERATURE = 0.07


def contrastive_loss(
    consumer_features,
    reference_features,
    pill_ids
):

    logits = (
        consumer_features @ reference_features.T
    ) / TEMPERATURE

    batch_size = len(pill_ids)

    targets = torch.arange(
        batch_size,
        device=logits.device
    )

    same_pill = torch.tensor(
        [
            [a == b for b in pill_ids]
            for a in pill_ids
        ],
        device=logits.device,
        dtype=torch.bool
    )

    diagonal = torch.eye(
        batch_size,
        dtype=torch.bool,
        device=logits.device
    )

    logits = logits.masked_fill(
        same_pill & ~diagonal,
        -1e4
    )

    return F.cross_entropy(
        logits,
        targets
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--gallery-csv",
        type=Path,
        required=True
    )

    args = parser.parse_args()


    train_dataset = CatalogMatchDataset(
        consumer_csv=DATA_DIR / "train.csv",
        reference_csv=args.gallery_csv
    )


    print("Computing device:", device)

    print(
        "Consumer training images:",
        train_dataset.num_consumers
    )

    print(
        "Available reference images:",
        train_dataset.num_references
    )

    print(
        "Total available observations:",
        len(train_dataset)
    )


    model = PillCNN(pretrained=False)

    model.load_state_dict(
        torch.load(
            WEIGHTS_DIR / "pill_cnn_metric_v2.pth",
            map_location="cpu",
            weights_only=True
        )
    )

    model = model.to(device)

    print("Continuing training from V2 checkpoint")


    # Freeze the backbone

    for parameter in model.backbone.parameters():

        parameter.requires_grad = False


    # Unfreeze final residual stage

    for parameter in model.backbone.layer4.parameters():

        parameter.requires_grad = True


    optimizer = torch.optim.Adam(
        model.backbone.layer4.parameters(),
        lr=LEARNING_RATE
    )


    print(
        "Trainable parameters:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )
    )


    # Randomize the reference catalog once.
    # Divide it across all five epochs.

    reference_order = torch.randperm(
        train_dataset.num_references
    ).tolist()


    for epoch in range(EPOCHS):

        consumer_indices = list(
            range(train_dataset.num_consumers)
        )


        # Select a different portion of
        # the reference catalog each epoch

        selected_references = reference_order[
            epoch::EPOCHS
        ]

        reference_indices = [
            train_dataset.num_consumers + index
            for index in selected_references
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


        print(
            f"\nEpoch {epoch + 1}/{EPOCHS}"
        )

        print(
            "Consumer observations:",
            len(consumer_indices)
        )

        print(
            "Reference observations:",
            len(reference_indices)
        )


        model.train()


        # Keep batch normalization statistics fixed

        for module in model.modules():

            if isinstance(module, nn.BatchNorm2d):

                module.eval()


        total_loss = 0.0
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


            optimizer.zero_grad()


            consumer_features = model.encode(
                consumer_images
            )

            reference_features = model.encode(
                reference_images
            )


            loss = contrastive_loss(
                consumer_features,
                reference_features,
                batch["pilltype_id"]
            )


            loss.backward()

            optimizer.step()


            batch_size = consumer_images.size(0)

            total_loss += loss.item() * batch_size

            total_samples += batch_size


            progress.set_postfix(
                loss=f"{loss.item():.4f}"
            )


        average_loss = total_loss / total_samples


        print(
            f"Epoch {epoch + 1} "
            f"average loss: {average_loss:.4f}"
        )


        # Save every epoch for validation comparison

        checkpoint_path = (
            WEIGHTS_DIR /
            f"pill_cnn_metric_v4_epoch_{epoch + 1}.pth"
        )

        torch.save(
            model.state_dict(),
            checkpoint_path
        )

        print(
            "Checkpoint saved:",
            checkpoint_path
        )


    final_path = (
        WEIGHTS_DIR / "pill_cnn_metric_v4.pth"
    )

    torch.save(
        model.state_dict(),
        final_path
    )


    print("\nTraining complete!")

    print(
        "Saved final epoch model:",
        final_path
    )


if __name__ == "__main__":

    main()