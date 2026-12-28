"""Compare V5 and V6 on the same full reference gallery and paired query images."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from pill_recognition.data.pill_dataset import PairedPillDataset, PillDataset, image_transform
from pill_recognition.models.pill_cnn import PillCNN
from pill_recognition.models.pill_matcher_v6 import PillMatcherV6

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"


@torch.inference_mode()
def encode(model, dataset, device, paired=False):
    features = []
    keys = ("front_image", "back_image") if paired else ("image",)
    loader = DataLoader(dataset, batch_size=32 if paired else 64, shuffle=False)
    for batch in tqdm(loader, desc="Encoding pairs" if paired else "Encoding gallery"):
        images = torch.stack([batch[k] for k in keys], dim=1).flatten(0, 1)
        vectors = model.encode(images.to(device))
        features.append(vectors.cpu().reshape(len(batch[keys[0]]), len(keys), -1))
    return torch.cat(features).numpy()


def gallery_index(df):
    if df.empty or df[["is_ref", "is_front", "pilltype_id"]].isna().any().any():
        raise ValueError("Empty gallery or missing reference labels")
    if not df["is_ref"].all() or df.duplicated(["pilltype_id", "is_front"]).any():
        raise ValueError("Expected unique reference images by ID and side")
    sides = df.assign(row=np.arange(len(df))).pivot(
        index="pilltype_id", columns="is_front", values="row"
    ).reindex(columns=[True, False]).sort_index()
    if sides.isna().any().any():
        raise ValueError("Every reference must have both front and back images")
    return sides.index.to_numpy(), sides.to_numpy(dtype=int)


def evaluate(model, device, matcher, ids, csv_path, workers, output_dir):
    dataset = PairedPillDataset(csv_path, image_transform)
    df = dataset.df
    if df.empty or not df["pilltype_id"].isin(ids).all():
        raise ValueError(f"Empty query set or missing gallery IDs in {csv_path}")
    queries = encode(model, dataset, device, paired=True)
    paths = [(ROOT / a, ROOT / b) for a, b in zip(df.front_path, df.back_path)]
    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rankings = pool.map(matcher.rank, queries, paths)
        for i, (baseline, ranked) in enumerate(tqdm(rankings, total=len(df), desc="Reranking")):
            target = df.pilltype_id.iloc[i]
            row = {"pilltype_id": target, "front_path": df.front_path.iloc[i],
                   "back_path": df.back_path.iloc[i]}
            for name, indices in (("v5", baseline), ("v6", ranked)):
                predictions = ids[indices]
                row[f"{name}_rank"] = int(np.flatnonzero(predictions == target)[0]) + 1
                row[f"{name}_prediction"] = predictions[0]
            row["v6_top5"] = "|".join(ids[ranked[:5]])
            results.append(row)

    report = pd.DataFrame(results)
    print(f"\n{csv_path.name}   {len(df)} query pairs   {len(ids)} gallery IDs")
    for name in ("v5", "v6"):
        ranks = report[f"{name}_rank"]
        for k in (1, 5):
            hits = int((ranks <= k).sum())
            print(f"{name.upper()} Top-{k}: {100 * hits / len(df):.2f}% ({hits}/{len(df)})")
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"pill_v6_{csv_path.stem}_results.csv"
    report.to_csv(output, index=False)
    print(f"Saved {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gallery-csv", type=Path, default=DATA / "reference_gallery.csv")
    parser.add_argument("--val-pairs-csv", "--pairs-csv", type=Path, default=DATA / "val_pairs.csv")
    parser.add_argument("--test-pairs-csv", type=Path, help="Optionally reuse the gallery for a final test")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "weights/pill_cnn_metric_v5.pth")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "evaluation")
    parser.add_argument("--workers", type=int, default=4, help="CPU threads for local matching")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    cv2.setNumThreads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}   Encoder: {args.checkpoint}")
    model = PillCNN(pretrained=False)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.to(device).eval()

    gallery = PillDataset(args.gallery_csv, image_transform)
    ids, indices = gallery_index(gallery.df)
    paths = np.array([ROOT / p for p in gallery.df.resolved_path], dtype=object)[indices]
    vectors = encode(model, gallery, device)[:, 0][indices]
    matcher = PillMatcherV6(vectors, paths)
    for csv_path in (args.val_pairs_csv, args.test_pairs_csv):
        if csv_path is not None:
            evaluate(model, device, matcher, ids, csv_path, args.workers, args.output_dir)


if __name__ == "__main__":
    main()
