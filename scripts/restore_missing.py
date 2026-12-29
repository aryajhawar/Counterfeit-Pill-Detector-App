from pathlib import Path
import shutil
import pandas as pd

P = Path(__file__).resolve().parent.parent / "data" / "packaging"
IMAGES = P / "raw" / "images" / "mobile_captured_drug_packs"
SORTED = P / "processed" / "sorted"

df = pd.read_csv(P / "labels.csv")
present = {p.name for p in SORTED.glob("*/*")}
missing = df[~df.filename.isin(present)]

for row in missing.itertuples():
    folder = SORTED / row.package_id
    folder.mkdir(exist_ok=True)
    shutil.copy2(IMAGES / row.filename, folder / row.filename)
print("Restored", len(missing), "photos")