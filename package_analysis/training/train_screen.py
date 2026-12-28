"""Audit the Kaggle medicine archive and train a source-label baseline."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold
import torch

from screening.fit import SPLITS, extract, fit, network

ROOT = Path(__file__).resolve().parents[1]

ARCHIVE = ROOT / "data/raw/medicine.zip"
PHOTOS = ROOT / "data/processed/benchmark"
SOURCE = "https://www.kaggle.com/datasets/surajkumarjha1/fake-vs-real-medicine-datasets-images"


def read_archive(archive, output):
    """Flatten the supplier's overlapping partitions. Never extract arbitrary zip paths."""
    output.mkdir(parents=True, exist_ok=True)
    seen, entries, overlap = set(), {}, {}
    with ZipFile(archive) as z:
        for split in SPLITS:
            ids = set()
            for path in sorted(z.namelist()):
                p = Path(path)
                if not path.startswith(f"dataset/{split}/") or p.suffix.lower() not in {".jpg",".png",".jpeg"}:
                    continue
                if p.parent.name not in {"Real", "Fake"}:
                    raise ValueError(f"Unexpected class: {p.parent.name}")
                label = int(p.parent.name == "Fake")
                raw = z.read(path)
                key = hashlib.sha256(raw).hexdigest()
                ids.add(key)
                if key in entries:
                    if label != entries[key]["target"]:
                        raise ValueError("Conflicting labels")
                    continue
                # Both classes pass through the same rasterization and compression.
                with Image.open(io.BytesIO(raw)) as im:
                    rgb = ImageOps.exif_transpose(im).convert("RGB")
                    rgb = rgb.resize((224, 224), Image.Resampling.BILINEAR)
                    dest = output / (key+".jpg")
                    rgb.save(dest, quality=90)
                entries[key] = dict(sample=key, target=label, original_format=p.suffix,
                                    image=str(dest.relative_to(ROOT)))
            overlap[split] = dict(unique=len(ids), shared_with_previous=len(ids & seen))
            seen.update(ids)
    if not entries:
        raise ValueError("No labeled medicine images")
    return pd.DataFrame(entries.values()), overlap


def assign_groups(x, hashes):
    """Cluster near copies before fitting, without using file extensions as predictors."""
    norm = torch.nn.functional.normalize(x)
    similar = (norm @ norm.T).numpy() >= .88
    for i, h in enumerate(hashes):
        similar[i] |= (hashes != h).sum(1) <= 8
    _, groups = connected_components(similar, directed=False)
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    torch.manual_seed(103)
    torch.set_num_threads(3)
    df, overlap = read_archive(args.archive, PHOTOS)
    print("Archive overlap:", overlap, flush=True)
    model = network("package")
    vectors = extract(model, df.image, root=ROOT)
    x = torch.stack([vectors[path] for path in df.image])
    hashes = []
    for path in df.image:
        pixels = cv2.imread(str(ROOT / path), cv2.IMREAD_GRAYSCALE)
        coeff = cv2.dct(cv2.resize(pixels, (32, 32)).astype(np.float32))[:8,:8].ravel()[1:]
        hashes.append(coeff > np.median(coeff))
    df["group"] = assign_groups(x, np.array(hashes))
    folds = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=103)
    df["split"] = "train"
    for i, (_, idx) in enumerate(folds.split(x, df.target, df.group)):
        if i < 2:
            df.loc[idx, "split"] = ["test", "val"][i]
    splits = {}
    for split in SPLITS:
        rows = df[df.split == split]
        if set(rows.target) != {0, 1}:
            raise ValueError(f"Missing class in {split}")
        splits[split] = (x[rows.index.to_numpy()],), rows
    out = ROOT / "evaluation/screening"
    out.mkdir(exist_ok=True, parents=True)
    print(pd.crosstab(df.split, df.target), df.group.nunique(), "clusters")
    df.to_csv(out / "package_partitions.csv", index=False)
    audit = dict(source=SOURCE, original_partitions=overlap, distinct_files=len(df),
                 groups=int(df.group.nunique()),
                 format_only_accuracy=float(((df.original_format == ".png") == df.target).mean()))
    (out / "package_audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    fit(model, "package", splits, "package_source", SOURCE)


if __name__ == "__main__":
    main()
