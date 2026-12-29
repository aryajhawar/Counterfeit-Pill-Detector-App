from pathlib import Path
import pandas as pd


def main():
    PACKAGING = Path(__file__).resolve().parent.parent / "data"
    SORTED = PACKAGING / "processed" / "sorted"

    rows = [{"filename": p.name, "package_id": p.parent.name}
            for p in SORTED.glob("*/*") if p.is_file() and p.suffix.lower() in {".jpeg", ".jpg", ".png"}
            and p.parent.name != "unsorted"]
    if not rows:
        raise SystemExit("No sorted package photos found. Existing labels preserved.")
    pd.DataFrame(rows).to_csv(PACKAGING / "labels.csv", index=False)
    print(len(rows), "photos,", len({r["package_id"] for r in rows}), "packages")


if __name__ == "__main__":
    main()
