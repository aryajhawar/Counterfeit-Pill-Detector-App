from pathlib import Path
import pandas as pd


def main():
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    PROCESSED = PROJECT_ROOT / "data" / "processed"
    OUTPUT = PROCESSED / "labels_draft.csv"

    if OUTPUT.exists():
        raise SystemExit("labels_draft.csv already exists, not overwriting it.")

    df = pd.read_csv(PROCESSED / "image_manifest.csv")
    timed = df.filename_type.isin(["timestamp", "img_timestamp"])
    t = pd.to_datetime(df.loc[timed, "capture_datetime"]).sort_values()
    df.loc[t.index, "draft_group"] = (t.diff().dt.total_seconds() > 30).cumsum()
    df.sort_values(["draft_group", "filename"]).to_csv(OUTPUT, index=False)
    print("Saved to:", OUTPUT)


if __name__ == "__main__":
    main()
