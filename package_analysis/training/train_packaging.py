import random
from pathlib import Path
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import transforms as T
from torchvision.models import resnet18, ResNet18_Weights


def main():
    torch.set_num_threads(4)
    random.seed(0)
    torch.manual_seed(0)

    P = Path(__file__).resolve().parent.parent / "data"
    IMAGES = P / "raw" / "images" / "mobile_captured_drug_packs"
    OUT = Path(__file__).resolve().parent.parent / "weights"
    OUT.mkdir(exist_ok=True)
    SIZE, EPOCHS, STEPS, K, N = 160, 12, 30, 8, 4  # 8 products x 4 photos per step

    # Same split as baseline_match.py: by filename order within each product
    df = pd.read_csv(P / "labels.csv").sort_values(["package_id", "filename"])
    pos = df.groupby("package_id").cumcount() / df.groupby("package_id").filename.transform("size")
    df["split"] = "train"
    df.loc[pos >= 0.6, "split"] = "val"
    df.loc[pos >= 0.8, "split"] = "test"
    df.to_csv(P / "splits.csv", index=False)
    train, val = df[df.split == "train"], df[df.split == "val"]
    print(len(train), "train,", len(val), "val,", df.package_id.nunique(), "products")

    def load(name):
        img = ImageOps.exif_transpose(Image.open(IMAGES / name)).convert("RGB")
        img.thumbnail((320, 320))
        return img

    cache = {n: load(n) for n in df.filename}

    norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    augment = T.Compose([
        T.RandomResizedCrop(SIZE, scale=(0.5, 1.0), ratio=(0.6, 1.6)),
        T.RandomRotation(180, fill=(128, 128, 128)),
        T.ColorJitter(0.4, 0.4, 0.4, 0.1),
        T.RandomGrayscale(0.2),
        T.ToTensor(), norm])
    plain = T.Compose([T.Resize((SIZE, SIZE)), T.ToTensor(), norm])

    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = torch.nn.Identity()
    for m in (model.conv1, model.bn1, model.layer1):  # freeze early layers for speed
        for p in m.parameters():
            p.requires_grad = False
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4)

    def embed(names, tf):
        x = torch.stack([tf(cache[n]) for n in names])
        return F.normalize(model(x), dim=1)

    def batch_hard_triplet(emb, labels, margin=0.3):
        d = torch.cdist(emb, emb)
        same = labels[:, None] == labels[None, :]
        eye = torch.eye(len(labels), dtype=torch.bool)
        hardest_pos = (d * (same & ~eye)).max(1).values
        hardest_neg = d.masked_fill(same, 1e9).min(1).values
        return F.relu(hardest_pos - hardest_neg + margin).mean()

    files = {c: g.filename.tolist() for c, g in train.groupby("package_id")}
    classes = list(files)
    idx = {c: i for i, c in enumerate(classes)}

    def evaluate():
        model.eval()
        with torch.no_grad():
            refs = {c: embed(f[::max(1, len(f) // 5)][:5], plain) for c, f in files.items()}
            hits = 0
            for row in val.itertuples():
                f = embed([row.filename], plain)[0]
                scores = {c: (r @ f).max().item() for c, r in refs.items()}
                hits += max(scores, key=scores.get) == row.package_id
        return hits / len(val)

    best = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0
        for _ in range(STEPS):
            names, labels = [], []
            for c in random.sample(classes, K):
                names += random.choices(files[c], k=N)
                labels += [idx[c]] * N
            loss = batch_hard_triplet(embed(names, augment), torch.tensor(labels))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        acc = evaluate()
        print(f"epoch {epoch}: loss {total / STEPS:.3f}, val accuracy {acc:.3f}", flush=True)
        if acc > best:
            best = acc
            torch.save(model.state_dict(), OUT / "packaging_resnet.pth")
    print("Best val accuracy:", round(best, 3))


if __name__ == "__main__":
    main()
