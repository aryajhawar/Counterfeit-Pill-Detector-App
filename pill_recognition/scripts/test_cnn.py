from pathlib import Path

import torch
from torch.utils.data import DataLoader

from pill_recognition.data.pill_dataset import (
    PairedPillDataset,
    image_transform
)

from pill_recognition.models.pill_cnn import PillCNN


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    # Select computing device
    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    print("Computing device:", device)


    # Load the paired dataset
    dataset = PairedPillDataset(
        csv_path=(
            PROJECT_ROOT / "data" /
            "processed" / "train_pairs.csv"
        ),
        transform=image_transform
    )

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0
    )


    # Initialize the neural network
    model = PillCNN(pretrained=True).to(device)

    model.eval()


    # Retrieve a batch
    batch = next(iter(loader))

    front_images = batch["front_image"].to(device)
    back_images = batch["back_image"].to(device)


    # Run feature extraction
    with torch.inference_mode():

        single_features = model.encode(front_images)

        paired_features = model(
            front_images,
            back_images
        )


    print("\n=== CNN TEST ===")

    print("Front input shape:", front_images.shape)
    print("Back input shape:", back_images.shape)

    print("Single embedding shape:", single_features.shape)
    print("Paired embedding shape:", paired_features.shape)

    print(
        "All features finite:",
        torch.isfinite(paired_features).all().item()
    )

    print(
        "Embedding norms:",
        torch.linalg.vector_norm(
            paired_features, dim=1
        ).cpu()
    )

    print(
        "Total model parameters:",
        sum(p.numel() for p in model.parameters())
    )

    print("\nCNN feature extraction successful!")


if __name__ == "__main__":
    main()
