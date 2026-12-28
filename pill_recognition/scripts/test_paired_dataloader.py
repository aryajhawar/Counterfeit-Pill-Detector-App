from pathlib import Path

import torch
from torch.utils.data import DataLoader

from pill_recognition.data.pill_dataset import (
    PairedPillDataset,
    image_transform
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"


def main():
    # Create paired training dataset
    train_dataset = PairedPillDataset(
        csv_path=DATA_DIR / "train_pairs.csv",
        transform=image_transform
    )

    print("=== PAIRED DATASET TEST ===")

    print("Number of pairs:", len(train_dataset))

    # Retrieve one paired observation
    sample = train_dataset[0]

    print("Front image shape:", sample["front_image"].shape)
    print("Back image shape:", sample["back_image"].shape)
    print("Pill type:", sample["pilltype_id"])


    # Create paired DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=16,
        shuffle=True,
        num_workers=0
    )


    # Retrieve a batch of paired observations
    batch = next(iter(train_loader))

    front_images = batch["front_image"]
    back_images = batch["back_image"]
    labels = batch["pilltype_id"]


    print("\n=== PAIRED DATALOADER TEST ===")

    print("Number of batches:", len(train_loader))
    print("Front batch shape:", front_images.shape)
    print("Back batch shape:", back_images.shape)
    print("Number of labels:", len(labels))

    print(
        "Front values finite:",
        torch.isfinite(front_images).all().item()
    )

    print(
        "Back values finite:",
        torch.isfinite(back_images).all().item()
    )


if __name__ == "__main__":
    main()
