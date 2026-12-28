from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

def create_pairs(df):

    pairs = []
    used_paths = set()

    for pill_id, group in df.groupby("pilltype_id"):

        fronts = group[
            group["is_front"] == True
        ].sort_values("resolved_path")

        backs = group[
            group["is_front"] == False
        ].sort_values("resolved_path")

        number_of_pairs = min(len(fronts), len(backs))

        for i in range(number_of_pairs):

            front_path = fronts.iloc[i]["resolved_path"]
            back_path = backs.iloc[i]["resolved_path"]

            pairs.append({
                "pilltype_id": pill_id,
                "front_path": front_path,
                "back_path": back_path,
                "pair_source": "pilltype_matched"
            })

            used_paths.add(front_path)
            used_paths.add(back_path)

    pairs_df = pd.DataFrame(
        pairs,
        columns=[
            "pilltype_id",
            "front_path",
            "back_path",
            "pair_source"
        ]
    )

    unpaired_df = df[
        ~df["resolved_path"].isin(used_paths)
    ].copy()

    return pairs_df, unpaired_df

for split in ["train", "val", "test"]:

    df = pd.read_csv(
        DATA_DIR / f"{split}.csv",
        dtype={"pilltype_id": str, "is_front": "boolean"}
    )

    pairs_df, unpaired_df = create_pairs(df)

    pairs_df.to_csv(
        DATA_DIR / f"{split}_pairs.csv",
        index=False
    )

    unpaired_df.to_csv(
        DATA_DIR / f"{split}_unpaired.csv",
        index=False
    )

    total_images = 2 * len(pairs_df) + len(unpaired_df)

    assert total_images == len(df), "Image count mismatch!"

    print(f"\n=== {split.upper()} ===")
    print("Original images:", len(df))
    print("Paired observations:", len(pairs_df))
    print("Images used in pairs:", 2 * len(pairs_df))
    print("Unpaired images:", len(unpaired_df))
    print("Total images accounted for:", total_images)