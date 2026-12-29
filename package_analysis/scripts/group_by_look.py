from pathlib import Path
import shutil
import torch
from PIL import Image, ImageOps
from torchvision.models import resnet18, ResNet18_Weights
from sklearn.cluster import AgglomerativeClustering


def main():
    PACKAGING = Path(__file__).resolve().parent.parent / "data"
    IMAGES = PACKAGING / "raw" / "images" / "mobile_captured_drug_packs"
    SORTED = PACKAGING / "processed" / "sorted"
    SORTED.mkdir(parents=True)  # stops if it already exists

    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval()
    prepare = weights.transforms()

    paths = sorted(p for p in IMAGES.iterdir()
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    features = []
    with torch.no_grad():
        for i, p in enumerate(paths, 1):
            img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
            f = model(prepare(img).unsqueeze(0))[0]
            features.append(f / f.norm())
            if i % 100 == 0:
                print(i, "of", len(paths))

    groups = AgglomerativeClustering(
        n_clusters=166, metric="cosine", linkage="average"
    ).fit_predict(torch.stack(features).numpy())

    for p, g in zip(paths, groups):
        folder = SORTED / f"group_{g:03d}"
        folder.mkdir(exist_ok=True)
        shutil.copy2(p, folder / p.name)
    print("Done")


if __name__ == "__main__":
    main()
