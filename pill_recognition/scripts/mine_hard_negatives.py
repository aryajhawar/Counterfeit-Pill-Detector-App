from pathlib import Path

import pandas as pd
import torch

from torch.utils.data import DataLoader
from tqdm import tqdm

from pill_recognition.data.pill_dataset import (
    PillDataset,
    image_transform
)

from pill_recognition.models.pill_cnn import PillCNN


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

WEIGHTS_DIR = PROJECT_ROOT / "weights"


device = torch.device(
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

NUM_HARD_NEGATIVES = 3

consumer_dataset = PillDataset(
    DATA_DIR / "train.csv",
    image_transform
)

reference_dataset = PillDataset(
    DATA_DIR / "train_reference.csv",
    image_transform
)


consumer_loader = DataLoader(
    consumer_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0
)

reference_loader = DataLoader(
    reference_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0
)


print("Consumer training images:", len(consumer_dataset))
print("Training reference images:", len(reference_dataset))

model = PillCNN(pretrained=False)

model.load_state_dict(
    torch.load(
        WEIGHTS_DIR / "pill_cnn_metric_v2.pth",
        map_location="cpu",
        weights_only=True
    )
)

model = model.to(device)

model.eval()

print("Loaded V2 model")

def extract_embeddings(loader, description):

    all_embeddings = []

    with torch.inference_mode():

        for batch in tqdm(loader, desc=description):

            images = batch["image"].to(device)

            embeddings = model.encode(images)

            all_embeddings.append(embeddings.cpu())

    return torch.cat(all_embeddings, dim=0)


consumer_embeddings = extract_embeddings(
    consumer_loader,
    "Extracting consumer embeddings"
)

reference_embeddings = extract_embeddings(
    reference_loader,
    "Extracting reference embeddings"
)


print("\nConsumer embeddings:", consumer_embeddings.shape)

print("Reference embeddings:", reference_embeddings.shape)

scores = (
    consumer_embeddings @ reference_embeddings.T
)

print("\nSimilarity matrix:", scores.shape)


consumer_df = consumer_dataset.df

reference_df = reference_dataset.df

pill_type_codes = {
    pill_id: index
    for index, pill_id in enumerate(
        sorted(reference_df["pilltype_id"].unique())
    )
}


consumer_codes = torch.tensor([
    pill_type_codes[pill_id]
    for pill_id in consumer_df["pilltype_id"]
])

reference_codes = torch.tensor([
    pill_type_codes[pill_id]
    for pill_id in reference_df["pilltype_id"]
])


same_type = (
    consumer_codes[:, None]
    == reference_codes[None, :]
)


consumer_sides = torch.tensor(
    consumer_df["is_front"].tolist(),
    dtype=torch.bool
)

reference_sides = torch.tensor(
    reference_df["is_front"].tolist(),
    dtype=torch.bool
)


same_side = (
    consumer_sides[:, None]
    == reference_sides[None, :]
)


valid_negatives = (~same_type) & same_side

negative_scores = scores.masked_fill(
    ~valid_negatives,
    float("-inf")
)

hard_scores, hard_indices = negative_scores.topk(
    k=NUM_HARD_NEGATIVES,
    dim=1
)


if not torch.isfinite(hard_scores).all():

    raise ValueError(
        "Insufficient valid hard negative candidates"
    )

print("\nHard negative indices:", hard_indices.shape)
print("Hard negative scores:", hard_scores.shape)

records = []

for i in range(len(consumer_df)):

    consumer_row = consumer_df.iloc[i]

    record = {
        "pilltype_id": consumer_row["pilltype_id"],
        "consumer_path": consumer_row["resolved_path"],
        "is_front": consumer_row["is_front"]
    }

    for j in range(NUM_HARD_NEGATIVES):

        reference_index = hard_indices[i, j].item()

        reference_row = reference_df.iloc[reference_index]

        assert (
            consumer_row["pilltype_id"]
            != reference_row["pilltype_id"]
        )

        assert (
            consumer_row["is_front"]
            == reference_row["is_front"]
        )

        record[f"negative_{j + 1}_path"] = (
            reference_row["resolved_path"]
        )

        record[f"negative_{j + 1}_pill_id"] = (
            reference_row["pilltype_id"]
        )

        record[f"negative_{j + 1}_similarity"] = (
            hard_scores[i, j].item()
        )

    records.append(record)


hard_negative_df = pd.DataFrame(records)


output_path = DATA_DIR / "train_hard_negatives.csv"

hard_negative_df.to_csv(
    output_path,
    index=False
)


print("\n=== HARD NEGATIVE SUMMARY ===")

print("Consumer samples:", len(hard_negative_df))

print(
    "Total negative associations:",
    len(hard_negative_df) * NUM_HARD_NEGATIVES
)

print(
    "Average hardest-negative similarity:",
    round(hard_scores[:, 0].mean().item(), 4)
)

print("\nSaved to:", output_path)