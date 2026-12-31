"""Natural same-brand challenges from manually reviewed, unmodified phone photographs."""

import csv
import json
from collections import Counter, defaultdict

import cv2
import torch

from package_analysis.scripts.inspect_print import inspect
from package_analysis.training.pack_data import CACHE
from package_analysis.training.pack_features import encoder
from package_analysis.training.print_audit.annotations import CATALOG, OUT


def requests(labels):
    for uid, actual in labels.items():
        if actual.startswith("flumox-"):
            yield uid, actual, actual, "matching"
            yield (
                uid,
                actual,
                ("flumox-500" if actual == "flumox-1000" else "flumox-1000"),
                "wrong_strength",
            )
        elif actual in {"diclac-75", "diflucan-150", "diclac-gel"}:
            yield uid, actual, actual, "matching"
        elif actual in {"diclac-150", "diflucan-50"}:
            yield (
                uid,
                actual,
                ("diclac-75" if actual == "diclac-150" else "diflucan-150"),
                "wrong_strength",
            )


def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    labels = json.loads((CATALOG.parent / "print_variants.json").read_text())
    model = json.loads((OUT / "selected.json").read_text())
    net = encoder()
    counters = defaultdict(lambda: defaultdict(Counter))
    rows = []
    for uid, actual, claim, condition in requests(labels):
        image = cv2.imread(str(CACHE / "mobile" / (uid + ".jpg")))
        item = inspect(image, claim, model=model, backbone=net)
        counters[actual.split("-")[0]][condition][item["result"]] += 1
        detail = item.get("fields", {}).get("dosage", {})
        rows.append(
            [
                uid,
                actual,
                claim,
                condition,
                item["result"],
                ",".join(item.get("flagged", [])),
                detail.get("ocr_number"),
                detail.get("comparison"),
            ]
        )
    print(dict(counters))
    with (OUT / "natural.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["uid", "actual", "claim", "condition", "result", "flags", "ocr_number", "comparison"]
        )
        writer.writerows(rows)
    (OUT / "natural.json").write_text(json.dumps(counters, indent=2) + "\n")


if __name__ == "__main__":
    main()
