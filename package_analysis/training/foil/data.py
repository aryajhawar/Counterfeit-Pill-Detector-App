"""Additional Pharmassist enrollment annotations on the 480 x 240 print grid."""

import csv
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from package_analysis.training.pack_data import CACHE, ROOT, manifest
from package_analysis.training.print_audit.annotations import BLISTER, catalog
from package_analysis.training.print_audit.registration import align

WORK = CACHE / "foil"
OUT = ROOT / "evaluation/foil"
REGIONS = ROOT / "data/foil_regions.json"

# Existing reference index, rotation, product lettering, stable line, numeric field, mark.
TRAIN = {
    "Becozinc": (2, 0, (119, 42, 196, 55), (40, 55, 202, 70), None, (173, 43, 196, 55)),
    "Cranmed": (2, 2, (77, 118, 292, 144), (17, 94, 310, 114), None, None),
    "D-Rise": (
        3,
        0,
        (51, 122, 141, 142),
        (55, 101, 161, 122),
        ((163, 101, 199, 123), "60000", "IU"),
        (311, 91, 347, 107),
    ),
    "D-Well": (
        0,
        0,
        (15, 96, 158, 118),
        (17, 120, 123, 135),
        ((157, 125, 188, 138), "60000", "IU"),
        None,
    ),
    "Eldoper": (2, 3, (39, 154, 275, 187), (37, 91, 335, 123), None, None),
    "Emeset": (
        2,
        3,
        (51, 32, 281, 48),
        (52, 7, 232, 32),
        ((208, 19, 234, 34), "4", "mg"),
        (51, 111, 183, 128),
    ),
    "GlimiSave M 0-5": (1, 0, (5, 72, 146, 92), (5, 40, 334, 73), None, (175, 158, 220, 177)),
    "Meftal 250 DT": (
        2,
        1,
        (22, 86, 244, 127),
        (16, 63, 220, 92),
        ((132, 92, 188, 115), "250", "mg"),
        None,
    ),
    "Melecobalamine": (
        1,
        1,
        (14, 54, 196, 83),
        (14, 31, 218, 57),
        ((117, 39, 169, 55), "500", "mcg"),
        (153, 157, 230, 180),
    ),
    "P-650": (
        0,
        3,
        (74, 153, 207, 178),
        (173, 123, 389, 149),
        ((171, 192, 206, 206), "650", "mg"),
        (289, 54, 375, 77),
    ),
    "Pacimol650": (
        0,
        0,
        (123, 151, 211, 171),
        (123, 113, 216, 133),
        ((207, 152, 242, 170), "650", "mg"),
        (124, 69, 159, 87),
    ),
    "Shelcal 500": (1, 0, (47, 87, 245, 111), (162, 109, 265, 129), None, (158, 145, 228, 164)),
    "Strepsils": (3, 3, (118, 87, 388, 114), (9, 87, 118, 99), None, None),
    "Vitamin E": (
        2,
        0,
        (19, 85, 115, 106),
        (23, 214, 359, 235),
        ((133, 120, 150, 134), "400", "I.U."),
        (170, 165, 237, 194),
    ),
}
VAL = {
    "Metronidazole": (
        3,
        3,
        (0, 116, 320, 135),
        (9, 28, 177, 44),
        ((194, 134, 265, 153), "200", "mg"),
        None,
    ),
    "Paracip-650": (
        4,
        0,
        (203, 130, 359, 159),
        (207, 80, 274, 98),
        ((71, 1, 104, 26), "650", "mg"),
        None,
    ),
    "Sibelium 10mg": (
        2,
        2,
        (20, 116, 150, 145),
        (22, 93, 276, 121),
        ((150, 120, 186, 145), "10", "mg"),
        (262, 67, 350, 90),
    ),
    "Zincovit": (0, 0, (148, 8, 303, 35), (287, 32, 342, 45), None, (150, 183, 203, 205)),
    "Zofer": (4, 0, (76, 44, 150, 67), (58, 18, 193, 44), ((161, 90, 172, 106), "4", "mg"), None),
}
HOLDOUT = {
    "Udapa-Trio": (
        2,
        0,
        (6, 95, 94, 116),
        (130, 58, 285, 78),
        ((251, 76, 277, 96), "500", "mg"),
        (322, 40, 356, 64),
    ),
    "M-Strong": (0, 0, (1, 58, 84, 78), (7, 44, 218, 62), None, (184, 149, 242, 187)),
    "Tayo60k": (4, 1, (21, 44, 135, 65), (18, 21, 148, 44), None, None),
    "Dolo-650": (
        4,
        3,
        (309, 133, 342, 197),
        (27, 77, 144, 91),
        ((84, 86, 116, 101), "650", "mg"),
        None,
    ),
    "Redotil": (
        2,
        0,
        (42, 65, 115, 80),
        (48, 40, 216, 56),
        ((65, 53, 94, 65), "100", "mg"),
        (201, 28, 287, 46),
    ),
}
GROUPS = {"train": TRAIN, "val": VAL, "holdout": HOLDOUT, "external": BLISTER}


def create():
    specs = dict(catalog()["pharmassist"])
    rows = manifest("pharmassist")
    for group in (TRAIN, VAL, HOLDOUT):
        for key, (idx, turn, title, line, dose, logo) in group.items():
            refs = [r for r in rows if r["role"] == "ref" and r["product"] == key]
            regions = dict(typography=title, logo=logo, information=line, dosage=dose and dose[0])
            specs[key] = dict(
                uid=refs[idx]["uid"],
                rotate=turn,
                regions={k: v for k, v in regions.items() if v},
                number=dose and dose[1],
                unit=dose and dose[2],
            )
    REGIONS.write_text(json.dumps(specs, indent=2) + "\n")
    return specs


def inputs(specs):
    with (ROOT / "evaluation/generalization/extra.csv").open() as stream:
        extra = list(csv.DictReader(stream))
    base = manifest("pharmassist")
    used = {s["uid"] for s in specs.values()}
    for split, products in GROUPS.items():
        for r in base + extra:
            k = r["product"]
            if k not in products:
                continue
            if split == "external" or (split == "holdout" and r["source"] != "extra"):
                if r["role"] != "query":
                    continue
            elif r["uid"] == specs[k]["uid"]:
                continue
            if r["uid"] in used:
                raise ValueError("Photo reuse")
            used.add(r["uid"])
            yield dict(uid=r["uid"], source=r["source"], product=k, split=split)


def prepare(row):
    uid = row["uid"]
    root = CACHE / "v2" if row["source"] == "extra" else CACHE
    path = root / row["source"] / (uid + ".jpg")
    photo = cv2.imread(str(path))
    if photo is None:
        raise FileNotFoundError(path)
    result, n = align(photo, "foil", row["product"])
    if result is not None:
        warp, support, H = result
        np.savez(WORK / (uid + ".npz"), warp=warp, support=support, H=H)
    return dict(row, aligned=int(result is not None), inliers=n)


def main():
    cv2.setNumThreads(1)
    WORK.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    specs = create()
    with ThreadPoolExecutor(5) as pool:
        rows = list(pool.map(prepare, inputs(specs)))
    print(Counter((r["split"], r["aligned"]) for r in rows))
    print(Counter(r["product"] for r in rows if r["aligned"]))
    with (OUT / "alignments.csv").open("w") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
