from pathlib import Path
import pandas as pd

PACKAGING = Path(__file__).resolve().parent.parent / "data" / "packaging"
SORTED = PACKAGING / "processed" / "sorted"

rows = [{"filename": p.name, "package_id": p.parent.name}
        for p in SORTED.glob("*/*") if p.parent.name != "unsorted"]
pd.DataFrame(rows).to_csv(PACKAGING / "labels.csv", index=False)
print(len(rows), "photos,", len({r["package_id"] for r in rows}), "packages")