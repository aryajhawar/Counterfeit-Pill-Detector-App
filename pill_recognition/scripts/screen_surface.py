"""Experimental surface comparison alongside the existing imprint decision."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from pill_recognition.models.surface import VERSION
from pill_recognition.models.surface_screen import predict
from pill_recognition.scripts import screen_imprint
from pill_recognition.training.pill_photos import prepare_pair
from pill_recognition.training.surface_data import BASE, MODEL, descriptors, digest, gallery


def load_model(path):
    params = json.loads(Path(path).read_text())
    if params["version"] != VERSION or params["imprint_sha256"] != digest(BASE/"selected.json"):
        raise ValueError("Incompatible surface or imprint model")
    if not all(0 < params[k] < 1 for k in ("threshold","mark_threshold")):
        raise ValueError("Invalid surface threshold")
    return params


def screen(front, back, checkpoint=MODEL, workers=4):
    model = load_model(checkpoint)
    with TemporaryDirectory() as folder:
        pair = prepare_pair(front,back,folder,set())
        prior = screen_imprint.screen(*pair, workers=workers)
        ref_paths = gallery()[prior["identified"]]
        q,ref = descriptors(np.array([pair]),np.array([ref_paths]))
        rows, *_ = predict(SimpleNamespace(query=q,ref=ref,rows=[prior]),model)
    candidate = rows[0]
    candidate.update(threshold=model["threshold"],mark_threshold=model["mark_threshold"],
                     flagged=bool(candidate["flagged"]),defect_status="undetermined")
    prior["experimental_surface"] = candidate
    prior["warning"] += " Mark review is trained on simulated image changes only."
    return prior


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--front",type=Path,required=True)
    parser.add_argument("--back",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path,default=MODEL)
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    try:
        print(json.dumps(screen(**vars(args)),indent=2,allow_nan=False))
    except (OSError,ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
