"""Create a local gallery of pill identification misses from an existing evaluation CSV."""
import argparse
import csv
from html import escape
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]


def photos(pair):
    pictures = []
    for side in ("front", "back"):
        path = (ROOT / pair[side+"_path"]).resolve()
        # Only embed photos from the local project. The report stays in evaluation/.
        relative = path.relative_to(ROOT)
        if not path.is_file():
            raise FileNotFoundError(relative)
        url = "../" + quote(relative.as_posix())
        pictures.append(f'<a href="{url}"><img loading="lazy" alt="{side}" src="{url}"></a>')
    return "".join(pictures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--version", choices=("v10", "v11", "v12"), default="v10")
    args = parser.parse_args()
    version = args.version
    previous = {"v10": "previous", "v11": "v10", "v12": "v11"}[version]
    stem = ROOT / "evaluation" / f"pill_{version}_{args.split}_pairs"
    output = stem.with_name(stem.name + "_misses.html")
    with (ROOT / "data/processed/reference_pairs.csv").open() as stream:
        gallery = {r["pilltype_id"]: r for r in csv.DictReader(stream)}
    with stem.with_name(stem.name + "_results.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    misses = sorted((r for r in rows if int(r[version+"_rank"]) > 1),
                    key=lambda r: (int(r[version+"_rank"]), float(r[version+"_gap"])))
    parts = [f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>{version.upper()} · {args.split} error review</title>
<style>
body{{color:#193049;background:#eef3f7;font:16px system-ui;margin:3vw}}
section{{padding:18px 24px;background:white;border-radius:14px;margin:22px 0}}
div{{display:grid;grid-template-columns:repeat(3,minmax(240px,1fr));gap:18px;overflow:auto}}
h2{{font-size:17px;margin:0 0 12px}}figure{{margin:0}}img{{width:49%;margin-right:1%;border-radius:6px}}
figcaption{{font-size:14px;overflow-wrap:anywhere}}b{{display:block;margin:5px 0}}
</style><h1>{version.upper()} · {args.split} error review</h1>
<p>{len(misses)} missed pairs out of {len(rows)}. Sorted by correct rank, then score gap.
Select any image to open the original. The gap between first and second place is uncalibrated.</p>"""]
    for i, row in enumerate(misses, 1):
        target, guess = row["pilltype_id"], row[version+"_prediction"]
        parts.append(f'<section><h2>#{i} &nbsp; Correct rank {int(row[version+"_rank"])} '
                     f'· Previous rank {int(row[previous+"_rank"])} · Gap {float(row[version+"_gap"]):.4f}</h2><div>')
        for name, pair, label in (("Query", row, "Front and back"),
                                  ("Correct reference", gallery[target], target),
                                  (f"{version.upper()} first choice", gallery[guess], guess)):
            parts.append(f'<figure>{photos(pair)}<figcaption><b>{name}</b>'
                         f'{escape(label)}</figcaption></figure>')
        parts.append("</div></section>")
    output.write_text("\n".join(parts + ["</html>"]), encoding="utf-8")
    print("Saved", output)


if __name__ == "__main__":
    main()
