"""Resolve a package image to a pill reference. Never infer an ID from a filename."""

import hashlib
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from package_analysis.models.boundary import canvas
from package_analysis.pipeline import read_photo
from package_analysis.reference_matching import similarity
from package_analysis.training.pack_data import CACHE
from package_analysis.training.pack_data import OUT as PACK
from package_analysis.training.pack_features import embed, encoder
from screening.guidance.artwork import INVENTORY, PILL, RAW, normalize, read


def gtin10(code):
    # Only an explicitly supported US drug GTIN format. Validate the check digit
    # and match all remaining digits against an enrolled split NDC.
    if not re.fullmatch(r"0{0,2}3[0-9]{11}", code):
        return None
    if sum(int(v) * (1 if i % 2 == 0 else 3) for i, v in enumerate(code[::-1])) % 10:
        return None
    return code[-11:-1]


def identifiers(ocr, rows):
    text = " ".join(ocr["text"]).upper().replace("–", "-").replace("—", "-")
    codes = {
        normalize(re.sub(r"\s", "", v))
        for v in re.findall(
            r"\bNDC\s*[:#-]?\s*([0-9]{4,5}\s*-\s*[0-9]{3,4}\s*-\s*[0-9]{1,2})(?![0-9])", text
        )
    }
    codes.discard(None)
    unpadded = defaultdict(set)
    for r in rows:
        unpadded[r["query"].replace("-", "")].add(r["ndc"])
    bar = set()
    for payload in ocr.get("codes", []):
        digits = gtin10(payload)
        if digits:
            bar.update(unpadded.get(digits, {"unknown"}))
    return codes, bar


def transcription(images, accurate=False):
    with TemporaryDirectory() as temp:
        paths = []
        for i, im in enumerate(images):
            p = Path(temp) / f"{i}.png"
            if not cv2.imwrite(str(p), im):
                raise OSError(p)
            paths.append(str(p))
        command = [CACHE / "read_guidance", "--accurate"] if accurate else [CACHE / "read_all"]
        result = subprocess.run(
            command,
            input="".join(p + "\n" for p in paths),
            text=True,
            capture_output=True,
            check=True,
            timeout=60 + 6 * len(paths),
        )
        lines = [json.loads(v) for v in result.stdout.splitlines()]
        if len(lines) != len(images):
            raise ValueError("Incomplete OCR")
        return lines


def enroll():
    rows = [r for r in read(INVENTORY) if r["status"] == "found"]
    if len({r["ndc"] for r in rows}) != len(rows) or len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("Ambiguous enrollment")
    rx = defaultdict(list)
    for r in map(
        json.loads,
        (PILL / "data/raw/rximage/MONGOexport/rximagesAll.json").read_text().splitlines(),
    ):
        rx[r["ndc11"]].append(r)
    photos = []
    for r in rows:
        p = RAW / (r["ndc"] + ".img")
        if (
            normalize(r["query"]) != r["ndc"]
            or hashlib.sha256(p.read_bytes()).hexdigest() != r["sha256"]
        ):
            raise ValueError("Wrong label panel or code")
        if r["pill_id"] and not r["pill_id"].startswith(r["ndc"] + "_"):
            raise ValueError("Unrelated pill reference")
        labels = rx[r["ndc"]]
        r["names"] = sorted(set(item["name"] for item in labels))
        r["labelers"] = sorted(set(item["labeler"] for item in labels))
        photos.append(read_photo(p))
    return rows, photos


def evidence(raw, rows, sim):
    sim = np.asarray(sim, dtype=float)
    if len(rows) < 2 or not np.isfinite(sim).all() or sim.shape != (len(rows),):
        raise ValueError("Invalid gallery comparison")
    indices = np.argsort(-sim)
    match = rows[indices[0]]
    codes, bars = identifiers(raw, rows)
    top = match["ndc"]
    tokens = set(re.findall(r"[a-z]{4,}", " ".join(raw["text"]).lower()))

    def words(strings):
        return set(re.findall(r"[a-z]{4,}", " ".join(strings).lower()))

    exclude = {
        "sodium",
        "hydrochloride",
        "tablet",
        "capsule",
        "oral",
        "release",
        "extended",
        "tablets",
        "pharmaceuticals",
        "laboratories",
        "pharma",
        "limited",
        "company",
        "health",
        "incorporated",
    }
    name = bool(tokens & (words(match["names"]) - exclude))
    labeler = bool(tokens & (words(match["labelers"]) - exclude))

    def doses(s):
        return set(
            re.sub(r"\s", "", x.lower())
            for x in re.findall(r"(?<![\d.,])\d+(?:\.\d+)?\s*(?:mcg|mg)\b", s, re.I)
        )

    printed = doses(" ".join(raw["text"]))
    expected = doses(" ".join(match["names"]))
    dose = "unknown"
    if printed and expected:
        dose = "agree" if printed == expected else "conflict"
    return dict(
        top=top,
        score=float(sim[indices[0]]),
        gap=float(sim[indices[0]] - sim[indices[1]]),
        ndc=sorted(codes),
        barcode=sorted(bars),
        name=name,
        labeler=labeler,
        dose=dose,
    )


def resolve(facts, policy):
    """Never use a visually similar box alone, or hide inconsistent printed evidence."""
    top = facts["top"]
    if policy not in {"both", "printed", "corroborated", "either"}:
        raise ValueError("Unknown package policy")
    if not np.isfinite([facts["score"], facts["gap"]]).all():
        return "uncertain"
    explicit = set(facts["ndc"] + facts["barcode"])
    if explicit and explicit != {top}:
        return "conflict"
    if facts["dose"] == "conflict":
        return "conflict"
    if facts["score"] < 0.70 or facts["gap"] < 0.01:
        return "uncertain"
    if not explicit:
        return "uncertain"
    if policy == "both" and not (facts["ndc"] and facts["barcode"]):
        return "uncertain"
    if policy == "printed" and not facts["ndc"]:
        return "uncertain"
    if policy == "corroborated" and not (
        facts["name"] or facts["labeler"] or facts["dose"] == "agree"
    ):
        return "uncertain"
    return "resolved"


def inspect(queries, rows, panels, accurate=False):
    """Use CNN 2's frozen ResNet projection and Apple Vision text and barcode reader."""

    def prep(im):
        return canvas(cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE) if im.shape[0] > im.shape[1] else im)

    net, device = encoder()
    x = embed(net, device, [prep(im) for im in panels + queries])
    with np.load(PACK / "selected.npz") as f:
        sim = similarity(x[len(panels) :], x[: len(panels)], dict(f))
    return [
        evidence(ocr, rows, s) for ocr, s in zip(transcription(queries, accurate), sim, strict=True)
    ]
