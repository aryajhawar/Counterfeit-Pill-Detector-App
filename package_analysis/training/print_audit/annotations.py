"""Manually read fields on enrolled *photos*, not medically verified product data.

Coordinates use a 480 x 240 grid after quarter-turns counterclockwise.
Each tuple is left, top, right, bottom. Dosage boxes cover the numeric part only.
"""

import json

from package_analysis.training.pack_data import CACHE, ROOT, manifest

WORK = CACHE / "print_audit"
OUT = ROOT / "evaluation/print_audit"
CATALOG = ROOT / "data/print_regions.json"
KINDS = ("dosage", "typography", "logo", "information")

# Reference number within product, rotation, product lettering, manufacturer mark,
# other stable printing, numeric strength and unit. Absent regions stay unknown.
MOBILE = {
    "flumox-1000": (
        7,
        3,
        (48, 20, 428, 44),
        (23, 199, 171, 235),
        (52, 9, 375, 22),
        ((252, 66, 316, 78), "500", "mg"),
    ),
    "betadine-solution": (
        2,
        3,
        (47, 11, 438, 33),
        None,
        (305, 210, 457, 236),
        ((238, 164, 264, 175), "10", "%"),
    ),
    "diclac-gel": (
        16,
        0,
        (11, 8, 141, 86),
        (351, 191, 467, 238),
        (9, 187, 90, 227),
        ((151, 11, 182, 90), "5", "%"),
    ),
    "alphintern": (0, 3, (34, 36, 458, 61), None, (56, 166, 436, 182), None),
    "ambezim": (
        0,
        0,
        (39, 88, 232, 132),
        (17, 194, 82, 224),
        (315, 188, 467, 209),
        ((81, 134, 93, 150), "5", "mg"),
    ),
    "betaderm": (
        2,
        0,
        (73, 66, 259, 130),
        (12, 77, 64, 169),
        (169, 43, 246, 69),
        ((165, 128, 185, 148), "0.1", "gm/100 gm"),
    ),
    "betadine-ointment": (
        5,
        0,
        (25, 10, 189, 73),
        None,
        (203, 40, 290, 110),
        ((101, 78, 115, 100), "10", "%"),
    ),
    "carbamide": (
        13,
        2,
        (306, 49, 420, 100),
        (59, 152, 104, 221),
        (311, 185, 390, 213),
        ((381, 109, 396, 134), "0.1", "g/g"),
    ),
    "cemicresto": (
        2,
        1,
        (69, 34, 423, 64),
        None,
        (76, 64, 230, 78),
        ((337, 64, 371, 78), "10", "mg"),
    ),
    "cetal": (
        1,
        0,
        (27, 93, 263, 124),
        (314, 15, 380, 61),
        (23, 19, 110, 39),
        ((88, 124, 108, 136), "500", "mg"),
    ),
    "cholerose": (
        0,
        0,
        (94, 60, 372, 116),
        None,
        (295, 186, 452, 218),
        ((375, 69, 403, 102), "10", "mg"),
    ),
    "ciprofloxacin": (
        2,
        0,
        (15, 59, 254, 89),
        (12, 189, 94, 227),
        (13, 141, 149, 165),
        ((16, 89, 52, 111), "500", "mg"),
    ),
    "congestal": (
        3,
        0,
        (44, 33, 353, 112),
        (345, 190, 411, 239),
        (11, 194, 91, 222),
        ((112, 139, 135, 156), "650", "mg"),
    ),
    "daktarin": (
        2,
        0,
        (41, 10, 265, 69),
        (340, 139, 434, 210),
        (41, 111, 125, 145),
        ((81, 80, 91, 98), "20", "mg/g"),
    ),
    "diclac-75": (
        4,
        2,
        (23, 70, 321, 119),
        (286, 129, 386, 226),
        (53, 202, 164, 223),
        ((24, 158, 80, 201), "75", "mg"),
    ),
    "diflucan-150": (
        2,
        0,
        (162, 13, 408, 56),
        (22, 13, 96, 49),
        (196, 205, 295, 230),
        ((161, 54, 213, 76), "150", "mg"),
    ),
    "flumox-500": (
        0,
        3,
        (30, 54, 340, 78),
        (176, 7, 325, 43),
        (30, 39, 472, 54),
        ((286, 78, 353, 89), "250", "mg"),
    ),
    "fucicort": (
        3,
        0,
        (149, 31, 284, 84),
        (9, 33, 88, 136),
        (154, 104, 240, 127),
        ((285, 145, 300, 166), "20", "mg/g"),
    ),
    "lamifen": (0, 2, (65, 91, 257, 184), None, (68, 22, 113, 54), None),
    "lamisil": (
        0,
        0,
        (30, 49, 239, 143),
        (392, 10, 434, 61),
        (109, 11, 282, 44),
        ((240, 59, 262, 136), "1", "%"),
    ),
    "metronidazole": (
        0,
        2,
        (10, 10, 160, 77),
        (308, 185, 454, 231),
        (12, 149, 184, 180),
        ((258, 20, 332, 68), "500", "mg"),
    ),
    "multirelax": (
        1,
        0,
        (56, 64, 318, 125),
        (344, 4, 458, 47),
        (86, 129, 295, 161),
        ((360, 151, 412, 205), "10", "mg"),
    ),
    "paramol": (
        0,
        2,
        (235, 28, 386, 81),
        (35, 34, 93, 106),
        (330, 203, 394, 230),
        ((246, 91, 281, 119), "500", "mg"),
    ),
    "prinorelax": (
        5,
        2,
        (13, 13, 259, 54),
        (48, 194, 171, 232),
        (36, 114, 239, 136),
        ((365, 31, 405, 55), "30", "mg"),
    ),
    "remowax": (
        1,
        3,
        (54, 29, 470, 52),
        (81, 216, 413, 240),
        (274, 9, 478, 26),
        ((53, 50, 74, 60), "5", "%"),
    ),
}
BLISTER = {
    "Acemiz": (
        1,
        0,
        (18, 101, 169, 118),
        (181, 59, 229, 83),
        (142, 11, 180, 24),
        ((218, 85, 237, 106), "100", "mg"),
    ),
    "Allegra": (
        2,
        0,
        (63, 75, 141, 90),
        None,
        (11, 86, 190, 107),
        ((255, 84, 282, 103), "180", "mg"),
    ),
    "Bifilac": (3, 0, (0, 89, 154, 137), None, (212, 136, 314, 155), None),
    "Cofsils": (3, 0, (185, 98, 360, 148), None, (181, 150, 290, 167), None),
    "Gelusil": (0, 0, (177, 45, 247, 62), None, (147, 16, 270, 46), None),
    "Gestorab": (
        1,
        0,
        (68, 83, 320, 136),
        None,
        (27, 136, 232, 154),
        ((208, 149, 234, 166), "20", "mg"),
    ),
    "Gluxit10": (3, 0, (11, 72, 93, 107), None, (8, 36, 260, 78), ((267, 24, 306, 62), "10", "mg")),
    "Montair": (
        2,
        0,
        (42, 196, 126, 224),
        (53, 118, 99, 139),
        (42, 162, 338, 201),
        ((347, 163, 361, 192), "5", "mg"),
    ),
}


# Hand-reviewed query labels for families containing several distinct packages.
# These IDs define evaluation truth. They are never available at prediction time.
VARIANTS = {
    "flumox": {"flumox-1000": {2, 3, 4, 7, 9, 10, *range(22, 31)}, "flumox-500": None},
    "betadine": {"betadine-solution": {6, 9, 12, 15, 19, 20}, "betadine-ointment": None},
    "diflucan": {"diflucan-50": {4, 5, 6, 7, 10, *range(23, 29)}, "diflucan-150": None},
    "diclac": {"diclac-150": {0, 1}, "diclac-gel": {2, 3, *range(18, 26)}, "diclac-75": None},
}


def variant_labels():
    rows = manifest("mobile")
    labels = {}
    for family, options in VARIANTS.items():
        queries = [r for r in rows if r["product"] == family and r["role"] == "query"]
        for i, r in enumerate(queries):
            labels[r["uid"]] = next(
                key for key, indices in options.items() if indices is None or i in indices
            )
    return labels


def create():
    catalog = {}
    for source, specs in (("mobile", MOBILE), ("pharmassist", BLISTER)):
        rows = manifest(source)
        catalog[source] = {}
        for key, (i, turn, title, mark, info, dose) in specs.items():
            refs = [r for r in rows if r["role"] == "ref" and r["product"] == key.split("-")[0]]
            r = refs[i]
            region = dict(
                typography=title, logo=mark, information=info, dosage=dose[0] if dose else None
            )
            catalog[source][key] = dict(
                uid=r["uid"],
                rotate=turn,
                regions={k: v for k, v in region.items() if v},
                number=dose[1] if dose else None,
                unit=dose[2] if dose else None,
            )
    (CATALOG.parent / "print_variants.json").write_text(
        json.dumps(variant_labels(), indent=2) + "\n"
    )
    CATALOG.write_text(json.dumps(catalog, indent=2) + "\n")


def catalog():
    return json.loads(CATALOG.read_text())


if __name__ == "__main__":
    create()
