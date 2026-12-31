"""Download pinned public studies and check their content before parsing."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/raw"
LOCAL = ROOT.parent / "pill_recognition/data/raw/spectral_pilot"
REPORT = ROOT / "evaluation"


def verify(download=False):
    RAW.mkdir(parents=True, exist_ok=True)
    for name, source in json.loads((ROOT / "sources.json").read_text()).items():
        path = RAW / name
        if path.exists():
            data = path.read_bytes()
        elif download:
            with urlopen(source["url"], timeout=90) as response:
                data = response.read()
        else:
            raise FileNotFoundError(f"Missing {path}. Run python -m spectral_analysis.sources")
        if hashlib.sha256(data).hexdigest() != source["sha256"]:
            raise ValueError(f"Checksum mismatch for {name}")
        if not path.exists():
            path.write_bytes(data)


if __name__ == "__main__":
    verify(download=True)
