from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader
from tqdm import tqdm

from pill_recognition.data.pill_dataset import (
    HardNegativeDataset,
    image_transform,
    train_image_transform
)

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
EPOCHS = 3
TEMPERATURE = 0.07

train_dataset = HardNegativeDataset(
    consumer_csv=DATA_DIR / "train.csv",
    reference_csv=DATA_DIR / "train_reference.csv",
    hard_negative_csv=(
        DATA_DIR / "train_hard_negatives.csv"
    ),
    transform=train_image_transform,
    reference_transform=image_transform
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)


print("Computing device:", device)
print("Training samples:", len(train_dataset))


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


# Freeze all pretrained backbone parameters
for parameter in model.backbone.parameters():

    parameter.requires_grad = False


# Unfreeze the final residual stage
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

def contrastive_loss(
    consumer_features,
    reference_features,
    negative_features,
    pill_ids
):

    # Original in-batch similarity scores
    logits = (
        consumer_features @ reference_features.T
    ) / TEMPERATURE

    batch_size = len(pill_ids)

    targets = torch.arange(
        batch_size,
        device=logits.device
    )

    # Exclude inappropriate same-pill negatives
    same_pill = torch.tensor(
        [
            [a == b for b in pill_ids]
            for a in pill_ids
        ],
        device=logits.device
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

    # Similarity to the mined hard negative
    hard_logits = (
        consumer_features * negative_features
    ).sum(
        dim=1,
        keepdim=True
    ) / TEMPERATURE

    # Add the hard negative to each row
    logits = torch.cat(
        [logits, hard_logits],
        dim=1
    )

    loss = F.cross_entropy(
        logits,
        targets
    )

    return loss

for epoch in range(EPOCHS):

    model.train()

    # Keep pretrained batch normalization statistics fixed
    for module in model.modules():

        if isinstance(module, nn.BatchNorm2d):
            module.eval()

    total_loss = 0.0

    progress = tqdm(
        train_loader,
        desc=f"Epoch {epoch + 1}/{EPOCHS}"
    )

    for batch in progress:

        consumer_images = batch["consumer_image"].to(device)

        reference_images = batch["reference_image"].to(device)

        negative_images = batch["negative_image"].to(device)


        # Reset gradients
        optimizer.zero_grad()


        # Forward pass
        consumer_features = model.encode(consumer_images)

        reference_features = model.encode(reference_images)

        negative_features = model.encode(negative_images)


        # Calculate contrastive loss
        loss = contrastive_loss(
            consumer_features,
            reference_features,
            negative_features,
            batch["pilltype_id"]
        )


        # Backpropagation
        loss.backward()


        # Update model weights
        optimizer.step()


        total_loss += loss.item()

        progress.set_postfix(
            loss=f"{loss.item():.4f}"
        )


    average_loss = total_loss / len(train_loader)

    print(
        f"Epoch {epoch + 1} "
        f"average loss: {average_loss:.4f}"
    )

    if epoch + 1 == 2:

        intermediate_path = (
            WEIGHTS_DIR /
            "pill_cnn_metric_v3_epoch_2.pth"
        )

        torch.save(
            model.state_dict(),
            intermediate_path
        )

        print("Checkpoint saved:", intermediate_path)

checkpoint_path = (
    WEIGHTS_DIR / "pill_cnn_metric_v3.pth"
)

torch.save(
    model.state_dict(),
    checkpoint_path
)

print("\nTraining complete!")
print("Saved model:", checkpoint_path)