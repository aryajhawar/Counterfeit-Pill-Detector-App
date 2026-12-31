"""Rebuild additional measurements with the same primary and secondary references."""

import json
from functools import lru_cache

import cv2
import numpy as np

from package_analysis.training.foil_recovery.data import OUT as RECOVERY
from package_analysis.training.foil_recovery.data import WORK as PREPARED
from package_analysis.training.foil_recovery.data import photo, records
from package_analysis.training.foil_recovery.gallery import match_alternate

OUT = RECOVERY.parent / "foil_ensemble"
WORK = PREPARED.parent / "ensemble"


@lru_cache(None)
def alternates():
    templates = json.loads((RECOVERY / "references.json").read_text())
    fits = json.loads((PREPARED / "matches.json").read_text())
    expected = json.loads((RECOVERY / "alternate.json").read_text())
    images = {}
    for r in records():
        key, uid = r["product"], r["uid"]
        if uid not in expected:
            continue
        if int(r["aligned"]) or r["split"] not in ("external", "holdout"):
            raise ValueError("Invalid alternate query")
        _, _, template, pairs = match_alternate(photo(r), key, templates[key], fits[uid])
        if template["uid"] != expected[uid]["reference"]:
            raise ValueError("Changed enrollment")
        images[uid] = (r, template, pairs)
    if set(images) != set(expected):
        raise ValueError("Missing fallback")
    return images


def patches(split):
    from package_analysis.training.foil_recovery.fields import patches as frozen

    if split != "alternate":
        yield from frozen(split)
        return
    for uid, (row, spec, pairs) in alternates().items():
        for kind, (a, b) in pairs.items():
            yield (
                dict(
                    product=row["product"],
                    uid=uid,
                    kind=kind,
                    case="original",
                    split=row["split"],
                    expected=spec["number"] if kind == "dosage" else "",
                ),
                a,
                b,
            )


def cache_alternate():
    from package_analysis.models.foil_digits import recover
    from package_analysis.models.foil_motion import extra
    from package_analysis.training.foil.features import features
    from package_analysis.training.foil_recovery.train import enrich
    from package_analysis.training.pack_features import encoder

    net = encoder()
    rows = []
    pairs = []
    for meta, a, b in patches("alternate"):
        rows.append(meta)
        pairs.append((a, b))
    base = features(rows, pairs, net)
    motion = np.stack([extra(a, b) for a, b in pairs])
    digits = recover(
        [
            (b, "", len(r["expected"]))
            for r, (_, b) in zip(rows, pairs, strict=True)
            if r["kind"] == "dosage"
        ],
        net[1],
    )
    rows, x = enrich(rows, base, motion, digits)
    np.save(WORK / "alternate_base.npy", x)
    (WORK / "alternate.json").write_text(json.dumps(rows))


def main():
    import torch

    from package_analysis.models.foil_evidence import read_ink

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    WORK.mkdir(exist_ok=True, parents=True)
    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    for split in ("train", "val", "external", "holdout", "alternate"):
        samples = [
            (im, meta["product"] if split != "alternate" else "", len(meta["expected"]))
            for meta, _, im in patches(split)
            if meta["kind"] == "dosage"
        ]
        values = read_ink(samples, device)
        (WORK / (split + "_ocr.json")).write_text(json.dumps(values))
        print(split, len(values), flush=True)
    cache_alternate()


if __name__ == "__main__":
    main()
