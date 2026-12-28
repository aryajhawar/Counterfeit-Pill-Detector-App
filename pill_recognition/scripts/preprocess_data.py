from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = (
    PROJECT_ROOT / "data" / "raw" / "ePillID_data"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load the original dataset labels
df = pd.read_csv(
    DATASET_ROOT / "all_labels.csv",
    dtype={
        "pilltype_id": str,
        "label": str,
        "label_code_id": str,
        "prod_code_id": str
    }
)

print("=== DATASET SUMMARY ===")
print("Total records:", len(df))
print("Unique pill types:", df["pilltype_id"].nunique())
print("Duplicate image paths:", df["image_path"].duplicated().sum())

print("\n=== IMAGE CATEGORIES ===")
print(df.groupby(["is_ref", "is_front"]).size())

def resolve_image_path(relative_path):
    candidates = [
        DATASET_ROOT / "classification_data" / relative_path,
        DATASET_ROOT / relative_path
    ]

    for path in candidates:
        if path.is_file():
            return path.relative_to(PROJECT_ROOT).as_posix()

    return None


df["resolved_path"] = df["image_path"].apply(resolve_image_path)

missing = df[df["resolved_path"].isna()]

print("\n=== FILE VALIDATION ===")
print("Images found:", df["resolved_path"].notna().sum())
print("Images missing:", len(missing))

if not missing.empty:
    print("\nExamples of missing images:")
    print(missing["image_path"].head().to_string(index=False))

    raise RuntimeError(
        "Some images could not be located. Check the dataset paths."
    )

reference_df = df[df["is_ref"] == True]

reference_pairs = []

for pill_id, group in reference_df.groupby("pilltype_id"):

    front_images = group[group["is_front"] == True]
    back_images = group[group["is_front"] == False]

    if len(front_images) == 1 and len(back_images) == 1:

        reference_pairs.append({
            "pilltype_id": pill_id,
            "front_path": front_images.iloc[0]["resolved_path"],
            "back_path": back_images.iloc[0]["resolved_path"]
        })

pairs_df = pd.DataFrame(
    reference_pairs,
    columns=["pilltype_id", "front_path", "back_path"]
)

print("\n=== REFERENCE PAIRS ===")
print("Unambiguous two-sided reference pairs:", len(pairs_df))
print(pairs_df.head().to_string(index=False))

df.to_csv(
    OUTPUT_DIR / "image_manifest.csv",
    index=False
)

pairs_df.to_csv(
    OUTPUT_DIR / "reference_pairs.csv",
    index=False
)

print("\nProcessed metadata saved successfully!")

print("\n=== ORIGINAL DATASET FOLDS ===")

for fold_file in sorted(
    (DATASET_ROOT / "folds").rglob("*.csv")
):
    if fold_file.stem.endswith("_all"):
        continue

    fold_df = pd.read_csv(fold_file)

    print("\nFold:", fold_file.name)
    print("Rows:", len(fold_df))
    print("Columns:", fold_df.columns.tolist())

    if "is_ref" in fold_df.columns:
        print("Image categories:")
        print(fold_df["is_ref"].value_counts())

print("\n=== UNIQUE PILL TYPES PER FOLD ===")

for fold_file in sorted(
    (DATASET_ROOT / "folds").rglob("*.csv")
):
    if fold_file.stem.endswith("_all"):
        continue

    fold_df = pd.read_csv(fold_file)

    print(
        fold_file.name,
        "Unique pill types:",
        fold_df["pilltype_id"].nunique()
    )

identical = df["label"].equals(df["pilltype_id"])

print("Label and pill type ID are identical:", identical)