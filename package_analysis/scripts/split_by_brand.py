from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
import csv, re, shutil


def main():
    # Step 1: leave BRANDS empty and run. Step 2: fill it in and run again.
    BRANDS = {"unsorted": ["ambezim", "relax"],
              "pseudoephedrine": ["cetal", "congestal"],
              "rosuvastatin": ["cholerose", "cemicresto"],
              "terbinafine": ["lamisil", "lamifen"]}
    # Example:
    # BRANDS = {"betamethasone": ["fucicort", "betaderm"],
    #           "chymotrypsin": ["alphintern", "ambezim"]}

    P = Path(__file__).resolve().parent.parent / "data" / "processed"
    SORTED = P / "sorted"

    with open(P / "ocr_text.csv", encoding="utf-8") as f:
        text = dict(csv.reader(f))

    def words_in(t):
        return re.findall(r"[a-z]{5,}", t)

    folders = [d for d in SORTED.iterdir() if d.is_dir()]
    overall = Counter(w for t in text.values() for w in set(words_in(t)))

    if not BRANDS:
        for d in sorted(folders):
            c = Counter(w for p in d.iterdir() for w in set(words_in(text.get(p.name, ""))))
            # words common in this folder but rare elsewhere are likely brand names
            best = sorted((w for w, n in c.items() if n >= 4),
                          key=lambda w: c[w] / overall[w], reverse=True)[:12]
            print(d.name, "->", ", ".join(best))
        raise SystemExit("Pick the brand names, fill in BRANDS, and run again.")

    for folder, brands in BRANDS.items():
        if not (SORTED / folder).is_dir():
            print("MISSING FOLDER:", folder)
            continue
        for p in list((SORTED / folder).iterdir()):
            words = words_in(text.get(p.name, ""))
            scores = {b: max((SequenceMatcher(None, b, w).ratio() for w in words), default=0)
                      for b in brands}
            best = max(scores, key=scores.get)
            dest = SORTED / (best if scores[best] >= 0.8 else "unsorted")
            dest.mkdir(exist_ok=True)
            shutil.move(str(p), str(dest / p.name))
            print(p.name, "->", dest.name)


if __name__ == "__main__":
    main()
