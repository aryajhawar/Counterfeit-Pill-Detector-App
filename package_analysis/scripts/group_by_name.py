from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
import csv, re, shutil
import numpy as np
import easyocr
from PIL import Image, ImageOps


def main():
    NAMES = ["flumox", "diclac", "diflucan", "paramol", "daktarin",
             "betadine", "rosuvastatin", "cyclobenzaprine", "ciprofloxacin",
             "metronidazole", "terbinafine", "pseudoephedrine",
             "chymotrypsin", "betamethasone", "carbamide"]  # leave empty the first time

    PACKAGING = Path(__file__).resolve().parent.parent / "data"
    IMAGES = PACKAGING / "raw" / "images" / "mobile_captured_drug_packs"
    CACHE = PACKAGING / "processed" / "ocr_text.csv"
    SORTED = PACKAGING / "processed" / "sorted"

    # Read the text once and save it, so reruns are fast
    done = {}
    if CACHE.exists():
        with open(CACHE, encoding="utf-8") as f:
            done = dict(csv.reader(f))

    paths = sorted(p for p in IMAGES.iterdir()
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    todo = [p for p in paths if p.name not in done]
    if todo:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        reader = easyocr.Reader(["en"])
        with open(CACHE, "a", newline="", encoding="utf-8") as f:
            for i, p in enumerate(todo, 1):
                img = ImageOps.exif_transpose(Image.open(p)).convert("L")
                img.thumbnail((1600, 1600))
                words = reader.readtext(np.array(img), detail=0,
                                        rotation_info=[90, 180, 270])
                done[p.name] = " ".join(words).lower()
                csv.writer(f).writerow([p.name, done[p.name]])
                f.flush()
                print(i, "of", len(todo), p.name)

    def words_in(text):
        return re.findall(r"[a-z]{5,}", text)

    if not NAMES:
        counts = Counter(w for t in done.values() for w in set(words_in(t)))
        for word, n in counts.most_common(100):
            print(word, n)
        raise SystemExit("Now put 15 medicine names in NAMES and run again.")

    SORTED.mkdir()  # stops if it already exists
    for p in paths:
        words = words_in(done[p.name])
        found = [n for n in NAMES
                 if any(SequenceMatcher(None, n.lower(), w).ratio() >= 0.8 for w in words)]
        folder = SORTED / (found[0] if len(found) == 1 else "unsorted")
        folder.mkdir(exist_ok=True)
        shutil.copy2(p, folder / p.name)


if __name__ == "__main__":
    main()
