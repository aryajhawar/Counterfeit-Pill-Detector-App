from pathlib import Path
from itertools import combinations
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = (
    PROJECT_ROOT / "data" / "raw" / "ePillID_data"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

folds = {}

for fold_file in sorted(
    (DATASET_ROOT / "folds").rglob("*.csv")
):
    if fold_file.stem.endswith("_all"):
        continue

    fold_number = int(fold_file.stem.split("_")[-1])

    folds[fold_number] = pd.read_csv(
        fold_file,
        dtype={"pilltype_id": str}
    )

print("Number of folds loaded:", len(folds))

print("\n=== FOLD OVERLAP CHECK ===")

for i, j in combinations(sorted(folds), 2):

    pill_types_i = set(folds[i]["pilltype_id"])
    pill_types_j = set(folds[j]["pilltype_id"])

    overlap = pill_types_i.intersection(pill_types_j)

    print(f"Fold {i} vs Fold {j}: {len(overlap)} overlapping types")

    if overlap:
        raise ValueError("Overlapping pill types detected!")

manifest = pd.read_csv(
    OUTPUT_DIR / "image_manifest.csv",
    dtype={"pilltype_id": str, "label": str}
)

consumer_manifest = manifest[manifest["is_ref"] == False]

reference_manifest = manifest[manifest["is_ref"] == True]

print("\n=== MANIFEST SUMMARY ===")
print("Consumer images:", len(consumer_manifest))
print("Reference images:", len(reference_manifest))

all_fold_images = pd.concat(
    list(folds.values()),
    ignore_index=True
)

if all_fold_images["image_path"].duplicated().any():
    raise ValueError("Duplicate images detected across folds!")

if set(all_fold_images["image_path"]) != set(
    consumer_manifest["image_path"]
):
    raise ValueError("Fold images do not match the consumer dataset!")

print("\nAll consumer images are accounted for.")

split_config = {
    "train": [0, 1, 2],
    "val": [3],
    "test": [4]
}

splits = {}

print("\n=== FINAL DATASET SPLITS ===")

for split_name, fold_numbers in split_config.items():

    selected_folds = pd.concat(
        [folds[number] for number in fold_numbers],
        ignore_index=True
    )

    selected_paths = set(selected_folds["image_path"])

    split_df = consumer_manifest[
        consumer_manifest["image_path"].isin(selected_paths)
    ].copy()

    splits[split_name] = split_df

    split_df.to_csv(
        OUTPUT_DIR / f"{split_name}.csv",
        index=False
    )

    print(f"\n{split_name.upper()}")
    print("Images:", len(split_df))
    print("Pill types:", split_df["pilltype_id"].nunique())

train_pill_types = set(splits["train"]["pilltype_id"])

train_reference = reference_manifest[
    reference_manifest["pilltype_id"].isin(train_pill_types)
].copy()

train_reference.to_csv(
    OUTPUT_DIR / "train_reference.csv",
    index=False
)

reference_manifest.to_csv(
    OUTPUT_DIR / "reference_gallery.csv",
    index=False
)

print("\n=== REFERENCE DATA ===")
print("Training reference images:", len(train_reference))
print("Gallery reference images:", len(reference_manifest))

print("\nDataset splitting complete!")