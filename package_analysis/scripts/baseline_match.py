from pathlib import Path
import pandas as pd
import torch
from PIL import Image, ImageOps
from torchvision.models import resnet18, ResNet18_Weights


def main():
    P = Path(__file__).resolve().parent.parent / "data"
    (P / "processed").mkdir(parents=True, exist_ok=True)
    IMAGES = P / "raw" / "images" / "mobile_captured_drug_packs"

    # Split each medicine's photos by time order: 60% train, 20% val, 20% test
    df = pd.read_csv(P / "labels.csv").sort_values(["package_id", "filename"])
    pos = df.groupby("package_id").cumcount() / df.groupby("package_id").filename.transform("size")
    df["split"] = "train"
    df.loc[pos >= 0.6, "split"] = "val"
    df.loc[pos >= 0.8, "split"] = "test"
    df.to_csv(P / "splits.csv", index=False)

    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval()
    prepare = weights.transforms()

    def embed(name):
        img = ImageOps.exif_transpose(Image.open(IMAGES / name)).convert("RGB")
        with torch.no_grad():
            f = model(prepare(img).unsqueeze(0))[0]
        return f / f.norm()

    # 5 reference photos per medicine, spread across the training photos
    refs = {}
    for name, g in df[df.split == "train"].groupby("package_id"):
        picks = g.filename.iloc[::max(1, len(g) // 5)][:5]
        refs[name] = torch.stack([embed(f) for f in picks])

    results = []
    for row in df[df.split == "val"].itertuples():
        f = embed(row.filename)
        scores = {n: (r @ f).max().item() for n, r in refs.items()}
        best = max(scores, key=scores.get)
        wrong = max(s for n, s in scores.items() if n != row.package_id)
        results.append((row.filename, row.package_id, best, scores[row.package_id], wrong))

    r = pd.DataFrame(results, columns=["filename", "actual", "guess", "right_score", "wrong_score"])
    r.to_csv(P / "processed" / "baseline_results.csv", index=False)
    print("Accuracy:", (r.actual == r.guess).mean().round(3))
    print((r.actual == r.guess).groupby(r.actual).mean().round(2))
    print(r[["right_score", "wrong_score"]].describe().round(3))


if __name__ == "__main__":
    main()
