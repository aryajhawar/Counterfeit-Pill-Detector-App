from pathlib import Path

import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from pill_recognition.data.pill_dataset import (
    PillDataset,
    PairedPillDataset,
    image_transform
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

# Standalone training images
single_dataset = PillDataset(
    csv_path=DATA_DIR / "train_unpaired.csv",
    transform=image_transform
)

# Paired training images
paired_dataset = PairedPillDataset(
    csv_path=DATA_DIR / "train_pairs.csv",
    transform=image_transform
)

print("=== DATASET COMPARISON ===")

print("Standalone samples:", len(single_dataset))
print("Paired observations:", len(paired_dataset))
print("Images in paired dataset:", 2 * len(paired_dataset))

single_loader = DataLoader(
    single_dataset,
    batch_size=4,
    shuffle=True,
    num_workers=0
)

paired_loader = DataLoader(
    paired_dataset,
    batch_size=4,
    shuffle=True,
    num_workers=0
)

single_batch = next(iter(single_loader))

paired_batch = next(iter(paired_loader))

def denormalize(image):

    mean = torch.tensor(
        [0.485, 0.456, 0.406]
    ).view(3, 1, 1)

    std = torch.tensor(
        [0.229, 0.224, 0.225]
    ).view(3, 1, 1)

    image = image * std + mean

    return image.clamp(0, 1)


def show_image(ax, tensor, title):

    image = denormalize(tensor)

    image = image.permute(1, 2, 0).numpy()

    ax.imshow(image)
    ax.set_title(title, fontsize=9)
    ax.axis("off")

fig, axes = plt.subplots(
    4, 3,
    figsize=(12, 12)
)

fig.suptitle(
    "Standalone vs Paired Pill Dataset",
    fontsize=16,
    fontweight="bold"
)


for i in range(4):

    # Standalone image
    single_image = single_batch["image"][i]

    single_id = single_batch["pilltype_id"][i]

    single_side = (
        "Front"
        if single_batch["is_front"][i].item()
        else "Back"
    )

    show_image(
        axes[i, 0],
        single_image,
        f"Standalone - {single_side}\n{single_id}"
    )

    # Paired front image
    front_image = paired_batch["front_image"][i]

    paired_id = paired_batch["pilltype_id"][i]

    show_image(
        axes[i, 1],
        front_image,
        f"Paired Front\n{paired_id}"
    )

    # Paired back image
    back_image = paired_batch["back_image"][i]

    show_image(
        axes[i, 2],
        back_image,
        f"Paired Back\n{paired_id}"
    )


plt.tight_layout(rect=(0, 0, 1, 0.95))

plt.show()