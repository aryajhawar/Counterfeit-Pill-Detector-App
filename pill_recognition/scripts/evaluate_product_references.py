"""Frozen external-reference audit, separate from the automatic 27-pair pilot."""

from collections import Counter

import cv2

from pill_recognition.scripts.prepare_mixed_view import (
    REPORT,
    ROOT,
    audit,
    read_rows,
    write_rows,
)
from pill_recognition.scripts.prepare_published_pills import face
from pill_recognition.scripts.screen_product import gallery_data, load, setup, supplied
from pill_recognition.training.imprint_data import digest
from pill_recognition.training.product_data import OUT

# Interior ellipses of front/back in NLM RxImage 600px composites. No captions.
VIAGRA = ("00069-4200-30", "00069-4210-30", "00069-4220-30")
CIALIS = ("00002-4462-30", "00002-4463-30", "00002-4464-30")
COARTEM = "00078-0568-45"
DP30 = "00555-0768-02"
BOXES = {
    **{k: ((166, 211, 106, 70), (458, 211, 106, 70)) for k in VIAGRA},
    **{k: ((300, 106, 134, 81), (300, 319, 134, 81)) for k in CIALIS},
    **{k: ((165, 211, 122, 122), (458, 211, 122, 122)) for k in (COARTEM, DP30)},
}
# Cross-source imprint families only. Do not assign by active ingredient alone.
PUBLISHED = {
    "example_17": (
        "example_08",
        "example_13",
        "example_14",
        "ct_202504",
        "vic_sep",
        "vic_feb",
        "qld_m30",
    ),
    "example_15": ("ct_202502", "ct_202603_w"),
}


def claims(row):
    if row["role"] == "exclude":
        return ()
    if row["product"] == "viagra":
        return VIAGRA
    if row["product"] == "cialis":
        return CIALIS
    if row["product"] == "coartem":
        return (COARTEM,)
    if row["example"] in ("example_06", "example_19", "example_20"):
        return (DP30,)
    for key, group in PUBLISHED.items():
        if row["example"] in group:
            return (key,)
    return ()


def views(row):
    return tuple(ROOT / row[k] for k in ("view_a", "view_b") if row[k])


def references(rows):
    root = ROOT / "data/raw/rximage"
    table = {r["ndc11"]: r for r in read_rows(root / "table.csv")}
    output = ROOT / "data/processed/product_profiles"
    output.mkdir(exist_ok=True, parents=True)
    refs = {}
    provenance = []
    for key, boxes in BOXES.items():
        src = root / table[key]["RXBASE 600"]
        image = cv2.imread(str(src))
        if image is None or image.shape[:2] != (450, 600):
            raise ValueError(f"Unexpected RxImage layout for {key}")
        paths = []
        for i, box in enumerate(boxes):
            p = output / f"{key}-{i}.png"
            if not cv2.imwrite(str(p), face(image, box)):
                raise OSError(p)
            paths.append(p)
        refs[key] = tuple(paths)
        provenance.append(dict(key=key, origin=src.name, sha256=digest(src)))
    for key in PUBLISHED:
        refs[key] = views(rows[key])
        for path in refs[key]:
            provenance.append(dict(key=key, origin=path.name, sha256=digest(path)))
    write_rows(OUT / "references.csv", provenance)
    return refs


def plan(rows):
    jobs = {}
    for key, row in rows.items():
        products = claims(row)
        for ref in products:
            if ref in rows and rows[ref]["source"] == row["source"]:
                raise ValueError("Query and reference source overlap")
        if products:
            jobs[key] = (views(row), products)
    return jobs


def main():
    setup()
    original = read_rows(REPORT / "combined.csv")
    checked = [r.copy() for r in original]
    audit(checked)
    if checked != original:
        raise ValueError("Changed published images")
    rows = {r["example"]: r for r in original}
    bank = gallery_data()
    model, profile = load(bank)
    jobs = plan(rows)
    refs = references(rows)
    paths = [p for group, _ in jobs.values() for p in group]
    decisions = supplied(paths, list(jobs.values()), bank, profile, model, external=refs)
    predictions = dict(zip(jobs, decisions, strict=True))
    output = []
    for k, r in rows.items():
        pred = predictions.get(k, {})
        status = (
            "scored"
            if pred
            else (
                "excluded"
                if r["role"] == "exclude"
                else "reference_only"
                if k in PUBLISHED
                else "no_independent_reference"
            )
        )
        output.append(
            dict(
                example=k,
                source=r["source"],
                product=r["product"],
                label=r["published_label"],
                status=status,
                references="|".join(claims(r)),
                nearest=pred.get("product", ""),
                score=pred.get("score", ""),
                threshold=pred.get("threshold", ""),
                flagged=int(pred["flagged"]) if pred else "",
            )
        )
    write_rows(OUT / "external.csv", output)
    print(Counter((r["status"], r["label"], r["flagged"]) for r in output))


if __name__ == "__main__":
    main()
