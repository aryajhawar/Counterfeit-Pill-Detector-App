from pathlib import Path
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import transforms as T
from torchvision.models import resnet18


def main():
    ROOT = Path(__file__).resolve().parent.parent
    P = ROOT / "data"
    (P / "processed").mkdir(parents=True, exist_ok=True)
    IMAGES = P / "raw" / "images" / "mobile_captured_drug_packs"
    SIZE = 160

    df = pd.read_csv(P / "splits.csv")
    print(pd.crosstab(df.filename.str[:4], df.split))  # which phones/sessions are in which split

    model = resnet18()
    model.fc = torch.nn.Identity()
    model.load_state_dict(torch.load(ROOT / "weights" / "packaging_resnet.pth", map_location="cpu", weights_only=True))
    model.eval()
    plain = T.Compose([T.Resize((SIZE, SIZE)), T.ToTensor(),
                       T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def embed(name):
        img = ImageOps.exif_transpose(Image.open(IMAGES / name)).convert("RGB")
        with torch.no_grad():
            return F.normalize(model(plain(img).unsqueeze(0)), dim=1)[0]

    train, test = df[df.split == "train"], df[df.split == "test"]
    refs = {c: torch.stack([embed(f) for f in g.filename.iloc[::max(1, len(g) // 5)][:5]])
            for c, g in train.groupby("package_id")}

    rows = []
    for r in test.itertuples():
        f = embed(r.filename)
        s = {c: (x @ f).max().item() for c, x in refs.items()}
        best = max(s, key=s.get)
        unknown = max(v for c, v in s.items() if c != r.package_id)  # own product removed
        rows.append((r.filename, r.package_id, best, s[best], unknown))

    out = pd.DataFrame(rows, columns=["filename", "actual", "guess", "best_score", "unknown_score"])
    out.to_csv(P / "processed" / "test_results.csv", index=False)
    print("Test accuracy:", round((out.actual == out.guess).mean(), 3), "on", len(out), "photos")
    print((out.actual == out.guess).groupby(out.actual).mean().round(2))
    print("Score when product IS known:\n", out.best_score.describe().round(3))
    print("Score when product is NOT known:\n", out.unknown_score.describe().round(3))


if __name__ == "__main__":
    main()
