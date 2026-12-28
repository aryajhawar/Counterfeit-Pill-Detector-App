from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


from pill_recognition.data.pill_dataset import (
    PairedPillDataset,
    image_transform
)

from pill_recognition.models.pill_cnn import PillCNN

from pill_recognition.models.similarity import compare_pill_embeddings

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

device = torch.device(
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

print("Computing device:", device)

reference_dataset = PairedPillDataset(
    DATA_DIR / "reference_pairs.csv",
    image_transform
)

validation_dataset = PairedPillDataset(
    DATA_DIR / "val_pairs.csv",
    image_transform
)


reference_loader = DataLoader(
    reference_dataset,
    batch_size=16,
    shuffle=False,
    num_workers=0
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=16,
    shuffle=False,
    num_workers=0
)


model = PillCNN(pretrained=False)

checkpoint_path = (
    PROJECT_ROOT / "weights" / "pill_cnn_metric_v5.pth"
)

model.load_state_dict(
    torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )
)

model = model.to(device)

model.eval()

print("Loaded trained model:", checkpoint_path.name)

print("Reference pairs:", len(reference_dataset))
print("Validation pairs:", len(validation_dataset))

def extract_embeddings(model, loader, description):

    all_embeddings = []
    all_labels = []

    with torch.inference_mode():

        for batch in tqdm(loader, desc=description):

            front_images = batch["front_image"].to(device)
            back_images = batch["back_image"].to(device)

            embeddings = model(
                front_images,
                back_images
            )

            all_embeddings.append(embeddings.cpu())

            all_labels.extend(batch["pilltype_id"])

    return torch.cat(all_embeddings, dim=0), all_labels

reference_embeddings, reference_ids = extract_embeddings(
    model,
    reference_loader,
    "Building reference gallery"
)

validation_embeddings, validation_ids = extract_embeddings(
    model,
    validation_loader,
    "Extracting validation embeddings"
)


print("\n=== EMBEDDING SHAPES ===")

print(
    "Reference embeddings:",
    reference_embeddings.shape
)

print(
    "Validation embeddings:",
    validation_embeddings.shape
)

scores = compare_pill_embeddings(
    validation_embeddings,
    reference_embeddings
)

print("\nSimilarity matrix shape:", scores.shape)

# Ensure the gallery has one pair per pill type
if len(set(reference_ids)) != len(reference_ids):
    raise ValueError("Duplicate pill types in gallery!")

reference_lookup = {
    pill_id: index
    for index, pill_id in enumerate(reference_ids)
}

missing_ids = set(validation_ids) - set(reference_ids)

if missing_ids:
    raise ValueError(
        f"Missing reference pill types: {missing_ids}"
    )


# Get the reference index of each correct answer
targets = torch.tensor([
    reference_lookup[pill_id]
    for pill_id in validation_ids
])


# Find the five highest-scoring candidates
top5_indices = scores.topk(
    k=5,
    dim=1
).indices


# Calculate Top-1 accuracy
top1_correct = (
    top5_indices[:, 0] == targets
).sum().item()


# Calculate Top-5 accuracy
top5_correct = (
    top5_indices == targets.unsqueeze(1)
).any(dim=1).sum().item()


total = len(validation_ids)

print("\n=== VALIDATION RESULTS ===")

print("Total queries:", total)

print(
    f"Top-1 accuracy: "
    f"{100 * top1_correct / total:.2f}%"
)

print(
    f"Top-5 accuracy: "
    f"{100 * top5_correct / total:.2f}%"
)

evaluation_records = []

for i in range(len(validation_ids)):

    actual_id = validation_ids[i]

    predicted_index = top5_indices[i, 0].item()

    predicted_id = reference_ids[predicted_index]

    actual_index = reference_lookup[actual_id]

    best_score = scores[i, predicted_index].item()

    actual_score = scores[i, actual_index].item()

    actual_rank = (
        scores[i] > actual_score
    ).sum().item() + 1

    evaluation_records.append({
        "actual_pill_id": actual_id,
        "predicted_pill_id": predicted_id,
        "correct": actual_id == predicted_id,
        "predicted_similarity": best_score,
        "actual_similarity": actual_score,
        "similarity_gap": best_score - actual_score,
        "actual_rank": actual_rank,
        "query_front_path": (
            validation_dataset.df.iloc[i]["front_path"]
        ),
        "query_back_path": (
            validation_dataset.df.iloc[i]["back_path"]
        ),
        "predicted_front_path": (
            reference_dataset.df.iloc[predicted_index]["front_path"]
        ),
        "predicted_back_path": (
            reference_dataset.df.iloc[predicted_index]["back_path"]
        ),
        "actual_front_path": (
            reference_dataset.df.iloc[actual_index]["front_path"]
        ),
        "actual_back_path": (
            reference_dataset.df.iloc[actual_index]["back_path"]
        )
    })


results_df = pd.DataFrame(evaluation_records)

evaluation_dir = PROJECT_ROOT / "evaluation"

evaluation_dir.mkdir(
    parents=True,
    exist_ok=True
)

output_path = (
    evaluation_dir /
    f"{checkpoint_path.stem}_results.csv"
)

results_df.to_csv(
    output_path,
    index=False
)


incorrect_df = results_df[
    results_df["correct"] == False
]

print("\n=== ERROR ANALYSIS ===")

print("Incorrect predictions:", len(incorrect_df))

print(
    "Average similarity gap:",
    incorrect_df["similarity_gap"].mean()
)

print(
    "Average correct-pill rank:",
    incorrect_df["actual_rank"].mean()
)

print("\nSaved evaluation results:", output_path)