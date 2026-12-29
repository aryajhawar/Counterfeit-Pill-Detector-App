from pathlib import Path
import pandas as pd
from PIL import Image, ImageOps


def main():
    P = Path(__file__).resolve().parent.parent / "data"
    IMAGES = P / "raw" / "images" / "mobile_captured_drug_packs"
    r = pd.read_csv(P / "processed" / "baseline_results.csv")
    bad = r[r.actual != r.guess]

    print(bad.groupby(["actual", "guess"]).size().sort_values(ascending=False))

    # Contact sheet: the first 24 mistakes, labeled with actual -> guess
    sheet = Image.new("RGB", (6 * 200, 4 * 200), "white")
    for i, row in enumerate(bad.head(24).itertuples()):
        img = ImageOps.exif_transpose(Image.open(IMAGES / row.filename)).convert("RGB")
        img.thumbnail((200, 200))
        sheet.paste(img, ((i % 6) * 200, (i // 6) * 200))
    sheet.save(P / "processed" / "mistakes.jpg")
    print("Saved mistakes.jpg")
    for i, row in enumerate(bad.head(24).itertuples()):
        print(i + 1, row.actual, "->", row.guess)


if __name__ == "__main__":
    main()
