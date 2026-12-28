from pathlib import Path

import torch
from torch.utils.data import DataLoader

from pill_recognition.data.pill_dataset import PillDataset, image_transform

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    # Create the training dataset
    train_dataset = PillDataset(
        csv_path=PROJECT_ROOT / "data" / "processed" / "train.csv",
        transform=image_transform
    )

    print("=== DATASET TEST ===")
    print("Number of samples:", len(train_dataset))

    # Retrieve one sample
    sample = train_dataset[0]

    print("Image shape:", sample["image"].shape)
    print("Image dtype:", sample["image"].dtype)
    print("Pill type:", sample["pilltype_id"])
    print("Is front:", sample["is_front"])
    print("Is reference:", sample["is_ref"])

    # Create the DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=16,
        shuffle=True,
        num_workers=0
    )

    # Retrieve one batch
    batch = next(iter(train_loader))

    images = batch["image"]
    labels = batch["pilltype_id"]

    print("\n=== DATALOADER TEST ===")
    print("Number of batches:", len(train_loader))
    print("Batch image shape:", images.shape)
    print("Number of labels:", len(labels))
    print("First five pill IDs:", labels[:5])
    print("All values finite:", torch.isfinite(images).all().item())


if __name__ == "__main__":
    main()
