from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from pill_recognition.data.pill_dataset import (
    PairedPillDataset,
    image_transform
)

from pill_recognition.models.pill_cnn import PillCNN

from pill_recognition.models.similarity import compare_pill_embeddings


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"


def main():
    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )


    # Load consumer and reference pairs
    query_dataset = PairedPillDataset(
        DATA_DIR / "val_pairs.csv",
        image_transform
    )

    reference_dataset = PairedPillDataset(
        DATA_DIR / "reference_pairs.csv",
        image_transform
    )


    # Select four different consumer pill types
    # that have corresponding reference pairs
    reference_ids = set(
        reference_dataset.df["pilltype_id"]
    )

    eligible_queries = query_dataset.df[
        query_dataset.df["pilltype_id"].isin(reference_ids)
    ].drop_duplicates(subset="pilltype_id")

    selected_queries = eligible_queries.head(4)

    query_indices = selected_queries.index.tolist()


    # Find the corresponding reference pairs
    reference_indices = []

    for pill_id in selected_queries["pilltype_id"]:

        matches = reference_dataset.df.index[
            reference_dataset.df["pilltype_id"] == pill_id
        ]

        reference_indices.append(matches[0])


    query_loader = DataLoader(
        Subset(query_dataset, query_indices),
        batch_size=4
    )

    reference_loader = DataLoader(
        Subset(reference_dataset, reference_indices),
        batch_size=4
    )


    # Initialize model
    model = PillCNN(pretrained=True).to(device)

    model.eval()


    # Retrieve image batches
    query_batch = next(iter(query_loader))

    reference_batch = next(iter(reference_loader))


    # Generate embeddings
    with torch.inference_mode():

        query_embeddings = model(
            query_batch["front_image"].to(device),
            query_batch["back_image"].to(device)
        )

        reference_embeddings = model(
            reference_batch["front_image"].to(device),
            reference_batch["back_image"].to(device)
        )

        scores = compare_pill_embeddings(
            query_embeddings,
            reference_embeddings
        )


    # Display similarity matrix
    print("\n=== SIMILARITY MATRIX ===")
    print(scores.cpu())


    # Display predictions
    print("\n=== REFERENCE MATCHING ===")

    for i in range(len(query_batch["pilltype_id"])):

        best_match = scores[i].argmax().item()

        actual_id = query_batch["pilltype_id"][i]

        predicted_id = reference_batch["pilltype_id"][best_match]

        similarity = scores[i, best_match].item()

        print("\nActual pill:", actual_id)
        print("Predicted pill:", predicted_id)
        print("Best similarity:", round(similarity, 4))
        print("Correct:", actual_id == predicted_id)


if __name__ == "__main__":
    main()
