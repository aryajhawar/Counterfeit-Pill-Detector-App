"""Find exact package-code label panels in DailyMed XML. Raw artwork stays local."""

import argparse
import csv
import hashlib
import json
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
PILL = ROOT / "pill_recognition"
DATA = PILL / "data/processed"
PRODUCT = PILL / "evaluation/screening/product"
RAW = ROOT / "package_analysis/data/raw/dailymed_guidance"
OUT = ROOT / "screening/evaluation/guidance"
API = "https://dailymed.nlm.nih.gov/dailymed/"
INVENTORY = OUT / "artwork.csv"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def normalize(code):
    if not re.fullmatch(r"(?:\d{4,5}-\d{4}-\d{2}|\d{5}-\d{3}-\d{2}|\d{5}-\d{4}-\d)", code):
        return None
    return "-".join(x.zfill(n) for x, n in zip(code.split("-"), (5, 4, 2)))


def rows_catalog():
    ids = [r["pilltype_id"] for r in read(DATA / "reference_pairs.csv")]
    counts = Counter(k.split("_")[0] for k in ids)
    rx = {r["ndc11"] for r in read(PILL / "data/raw/rximage/table.csv")}
    for split in ("val", "test"):
        for k in sorted({r["pilltype_id"] for r in read(DATA / f"{split}_pairs.csv")}):
            ndc = k.split("_")[0]
            if ndc in rx and counts[ndc] == 1:
                yield dict(split=split, pill_id=k, ndc=ndc)


def candidates():
    yield from rows_catalog()
    used = {r["ndc"] for r in rows_catalog()}
    # Published-example reference families. Keep outside catalog model selection.
    for ndc in (
        "00069-4200-30",
        "00069-4210-30",
        "00069-4220-30",
        "00002-4462-30",
        "00002-4463-30",
        "00002-4464-30",
        "00078-0568-45",
        "00555-0768-02",
    ):
        if ndc not in used:
            yield dict(split="external", pill_id="", ndc=ndc)


def get(url):
    if not url.startswith(API):
        raise ValueError("Unexpected media host")
    time.sleep(0.55)
    with urlopen(url, timeout=14) as response:
        data = response.read(12_000_001)
    if len(data) > 12_000_000:
        raise ValueError("Oversized response")
    return data


def panel(xml, code):
    root = ET.fromstring(xml)
    for node in root.iter():
        node.tag = node.tag.split("}")[-1]
    for s in root.iter("section"):
        if s.find("code") is None or s.find("code").get("code") != "51945-4":
            continue
        codes = {
            normalize(x)
            for x in re.findall(r"(?<!\d)\d{4,5}-\d{3,4}-\d{1,2}(?!\d)", " ".join(s.itertext()))
        }
        if codes != {code}:
            continue
        names = [
            n.get("value", "")
            for n in s.iter("reference")
            if re.fullmatch(r"[\w.-]+\.(?:jpe?g|png)", n.get("value", ""), re.I)
        ]
        if len(names) == 1:
            return names[0]
    return None


def fetch(row):
    code = row["ndc"]
    path = RAW / (code + ".img")
    parts = code.split("-")
    result = dict(**row, query="", status="no_listing", setid="", version="", url="", sha256="")
    try:
        for i, part in enumerate(parts):
            if not part.startswith("0"):
                continue
            query = "-".join(parts[:i] + [part[1:]] + parts[i + 1 :])
            result["query"] = query
            listings = json.loads(get(API + "services/v2/spls.json?ndc=" + query))["data"]
            if not listings:
                continue
            result["status"] = "ambiguous" if len(listings) > 1 else "no_unique_panel"
            if len(listings) != 1:
                break
            listing = listings[0]
            sid = listing["setid"]
            result.update(setid=sid, version=listing["spl_version"])
            name = panel(get(API + "services/v2/spls/" + sid + ".xml"), code)
            if not name:
                break
            url = API + "image.cfm?" + urlencode(dict(setid=sid, name=name))
            data = get(url)
            if not data.startswith((b"\xff\xd8", b"\x89PNG")):
                raise ValueError("Not a label image")
            result.update(url=url, status="found", sha256=hashlib.sha256(data).hexdigest())
            path.write_bytes(data)
            break
    except Exception as e:
        result["status"] = type(e).__name__ + str(getattr(e, "code", ""))
    return result


def restore(row):
    if row["status"] != "found":
        return
    path = RAW / (row["ndc"] + ".img")
    data = path.read_bytes() if path.exists() else get(row["url"])
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"Changed DailyMed artwork for {row['ndc']}")
    if not path.exists():
        path.write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discover", action="store_true")
    args = parser.parse_args()
    RAW.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(2) as pool:
        if args.discover:
            rows = []
            for r in pool.map(fetch, candidates()):
                rows.append(r)
                if len(rows) % 20 == 0:
                    print(len(rows), Counter(x["status"] for x in rows), flush=True)
            write(INVENTORY, rows)
            print(Counter(x["status"] for x in rows))
        else:
            list(pool.map(restore, read(INVENTORY)))
