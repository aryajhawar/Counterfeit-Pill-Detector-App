"""Score failed primary registrations using the selected model and secondary references."""

import json

import cv2
import torch

from package_analysis.scripts.inspect_recovery import fallback
from package_analysis.training.foil_recovery.data import (
    OUT,
    REGIONS,
    WORK,
    photo,
    records,
)
from package_analysis.training.pack_features import encoder


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    model = json.loads((OUT / "selected.json").read_text())
    specs = json.loads(REGIONS.read_text())
    fits = json.loads((WORK / "matches.json").read_text())
    net = encoder()
    recovered = {}
    for r in records():
        if r["split"] not in ("external", "holdout") or int(r["aligned"]):
            continue
        key = r["product"]
        uid = r["uid"]
        answer = fallback(photo(r), key, specs[key], model, net, fits[uid])
        if answer is not None:
            recovered[uid] = answer
    print("Alternate matches", len(recovered))
    (OUT / "alternate.json").write_text(json.dumps(recovered, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
