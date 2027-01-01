"""Measure package recognition and precompute the scores needed by the decision trials."""

import json

import cv2
import numpy as np

from pill_recognition.scripts.screen_product import gallery_data, load, setup, supplied
from screening.guidance.artwork import OUT, PILL, PRODUCT, read, write
from screening.guidance.reader import CACHE, PACK, enroll, identifiers, inspect, resolve


def probe(im):
    """Deterministic perspective, lower resolution and JPEG degradation of the same art."""
    h, w = im.shape[:2]
    size = (max(96, round(0.82 * w)), max(96, round(0.82 * h)))
    box = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    target = np.float32(
        [[0.02 * w, 0.035 * h], [0.98 * w, 0.01 * h], [0.97 * w, 0.99 * h], [0.01 * w, 0.97 * h]]
    )
    warped = cv2.warpPerspective(
        im, cv2.getPerspectiveTransform(box, target), (w, h), borderValue=(180, 180, 180)
    )
    low = cv2.resize(warped, size, interpolation=cv2.INTER_AREA)
    return cv2.imdecode(
        cv2.imencode(".jpg", low, [cv2.IMWRITE_JPEG_QUALITY, 80])[1], cv2.IMREAD_COLOR
    )


def negatives(rows):
    # Audit existing out-of-catalog package text. No ID resolution without an explicit code.
    results = {}
    for source in ("mobile", "pharmassist"):
        table = {
            r["uid"]: r
            for r in map(json.loads, (CACHE / source / "text.jsonl").read_text().splitlines())
        }
        queries = [
            r
            for r in read(PACK / "manifest.csv")
            if r["source"] == source and r["role"] == "query" and r["split"] in ("test", "external")
        ]
        hits = 0
        for q in queries:
            codes, bars = identifiers(table[q["uid"]], rows)
            if (codes | bars) & {r["ndc"] for r in rows}:
                hits += 1
        results[source] = dict(queries=len(queries), enrolled_code_hits=hits)
    return results


def jobs(split, rows, facts):
    """Include wrong packages by cycling to another ID within this split."""
    targets = {r["ndc"]: r["pill_id"] for r in rows if r["pill_id"]}
    enrolled = sorted(r["ndc"] for r in rows if r["split"] == split)
    if len(enrolled) < 2:
        raise ValueError("Need two different packages per split")
    cycle = dict(zip(enrolled, enrolled[1:] + enrolled[:1]))
    for i, row in enumerate(read(PRODUCT / f"{split}.csv")):
        ndc = row["front_product"].split("_")[0]
        if ndc not in cycle:
            continue
        assert targets[ndc] == row["front_product"]
        kinds = [(row["condition"], ndc)]
        if row["condition"] == "matched":
            kinds.append(("wrong_package", cycle[ndc]))
        for kind, package in kinds:
            top = facts[package]["top"]
            yield (
                dict(
                    index=i,
                    condition=kind,
                    package=package,
                    front_product=row["front_product"],
                    observed=targets.get(top, ""),
                    automatic=float(row["automatic_score"]),
                    imprint=int(row["imprint"]),
                    prior=int(row["automatic"]),
                    supplied="",
                ),
                row,
            )


def pairs(split, rows, facts, bank, profile, model, folder=OUT):
    records = []
    todo = []
    work = []
    for rec, r in jobs(split, rows, facts):
        records.append(rec)
        if resolve(facts[rec["package"]], "either") != "resolved" or not rec["observed"]:
            continue
        if rec["observed"] == r["front_product"]:
            # Identical photos and reference ID as the frozen product experiment.
            rec["supplied"] = float(r["supplied_score"])
        else:
            todo.append(rec)
            work.append(((PILL / r["front"], PILL / r["back"]), [rec["observed"]]))
    if work:
        out = supplied([p for pair, _ in work for p in pair], work, bank, profile, model)
        for rec, score in zip(todo, out, strict=True):
            rec["supplied"] = score["score"]
    write(folder / f"{split}_inputs.csv", records)


def main(accurate=False):
    folder = OUT / "accurate" if accurate else OUT
    folder.mkdir(exist_ok=True, parents=True)
    setup()
    rows, images = enroll()
    observations = inspect([probe(im) for im in images], rows, images, accurate)
    facts = {row["ndc"]: f for row, f in zip(rows, observations, strict=True)}
    for r in rows:
        facts[r["ndc"]]["split"] = r["split"]
    (folder / "evidence.json").write_text(json.dumps(facts, indent=2, allow_nan=False) + "\n")
    print("Captured", len(facts), "labels", flush=True)
    if not accurate:
        (OUT / "unrelated.json").write_text(json.dumps(negatives(rows), indent=2) + "\n")
    bank = gallery_data()
    model, profile = load(bank)
    for split in ("val", "test"):
        pairs(split, rows, facts, bank, profile, model, folder)


if __name__ == "__main__":
    main()
