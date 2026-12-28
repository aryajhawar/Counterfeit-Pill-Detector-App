"""Inventory the original Roboflow COCO export without changing the archive or labels."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/roboflow/counterfeit_med_detection_v1"
OUT = ROOT / "data/processed/roboflow/counterfeit_med_detection_v1"


def unpack(archive, raw):
    with ZipFile(archive) as z:
        for member in z.infolist():
            target = (raw / member.filename).resolve()
            if not target.is_relative_to(raw.resolve()):
                raise ValueError("Unsafe archive member")
            if member.is_dir():
                continue
            if target.suffix.lower() not in {".jpg", ".jpeg", ".png", ".txt", ".json"}:
                raise ValueError(f"Unexpected member {member.filename}")
            content = z.read(member)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if target.read_bytes() != content:
                    raise ValueError(f"Existing file differs: {target}")
            else:
                target.write_bytes(content)


def write_csv(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def index(raw, out):
    images, boxes = [], []
    partitions, labels = defaultdict(set), defaultdict(set)
    for split in ("train", "valid", "test"):
        coco = json.loads((raw / split / "_annotations.coco.json").read_text())
        classes = {c["id"]: c["name"] for c in coco["categories"]}
        lookup = {}
        for img in coco["images"]:
            p = (raw / split / img["file_name"]).resolve()
            if not p.is_relative_to((raw / split).resolve()) or img["id"] in lookup:
                raise ValueError("Invalid image path or duplicate ID")
            with Image.open(p) as im:
                if im.size != (img["width"], img["height"]):
                    raise ValueError(f"Dimension mismatch: {p}")
                im.verify()
            key = hashlib.sha256(p.read_bytes()).hexdigest()
            partitions[key].add(split)
            row = dict(split=split, image_id=img["id"], path=str(p.relative_to(raw.resolve())),
                       original_name=img.get("extra", {}).get("name", ""), sha256=key,
                       width=img["width"], height=img["height"], labels=set())
            lookup[img["id"]] = row
            images.append(row)
        for ann in coco["annotations"]:
            row = lookup[ann["image_id"]]
            category = classes[ann["category_id"]]
            row["labels"].add(category)
            x, y, w, h = ann["bbox"]
            valid = (x >= 0 and y >= 0 and w > 0 and h > 0 and
                     x+w <= row["width"]+.01 and y+h <= row["height"]+.01)
            boxes.append(dict(split=split, image_id=ann["image_id"], annotation_id=ann["id"],
                              label=category, x=x, y=y, width=w, height=h, in_bounds=valid))
    unique = {}
    for row in images:
        key = row["sha256"]
        row["labels"] = "|".join(sorted(row["labels"]))
        labels[key].add(row["labels"])
        row["cross_split_duplicate"] = len(partitions[key]) > 1
        unique.setdefault(key, row)
    for row in images:
        row["conflicting_label_sets"] = len(labels[row["sha256"]]) > 1
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/"images.csv", images)
    write_csv(out/"annotations.csv", boxes)
    write_csv(out/"unique_images.csv", list(unique.values()))
    summary = dict(images=len(images), original_splits=Counter(i["split"] for i in images),
                   distinct_files=len(unique), redundant_copies=len(images)-len(unique),
                   files_in_multiple_splits=sum(len(s)>1 for s in partitions.values()),
                   conflicting_label_sets=sum(len(s)>1 for s in labels.values()),
                   mixed_images=sum("|" in i["labels"] for i in images),
                   boxes=Counter(b["label"] for b in boxes),
                   out_of_bounds=sum(not b["in_bounds"] for b in boxes),
                   paired_pill_metadata=False, used_for_pill_training=False)
    (out/"audit.json").write_text(json.dumps(summary, indent=2)+"\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.archive:
        unpack(args.archive, RAW)
    print(json.dumps(index(RAW, OUT), indent=2))
