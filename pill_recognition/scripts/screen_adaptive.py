"""Inspect the experimental ensemble alongside the two visual baselines."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from pill_recognition.models.adaptive import BRANCHES, VERSION, features, predict, quality
from pill_recognition.models.pair_anomaly import research_label
from pill_recognition.models.surface_screen import predict as surface_predict
from pill_recognition.scripts import screen_imprint, screen_surface
from pill_recognition.training.adaptive_data import MODEL, dependencies
from pill_recognition.training.pill_photos import prepare_pair
from pill_recognition.training.surface_data import descriptors, gallery


def load_model(path):
    model = json.loads(Path(path).read_text())
    if model["version"]!=VERSION or model["depends"]!=dependencies():
        raise ValueError("Incompatible adaptive model or changed visual weights")
    if not 0 < model["threshold"] < 1:
        raise ValueError("Invalid adaptive threshold")
    return model


def screen(front, back, checkpoint=MODEL, workers=4):
    model = load_model(checkpoint)
    surface = screen_surface.load_model(screen_surface.MODEL)
    with TemporaryDirectory() as folder:
        pair = prepare_pair(front,back,folder,set())
        prior,imp,heads = screen_imprint.screen(*pair,workers=workers,with_evidence=True)
        references = gallery()[prior["identified"]]
        q,ref = descriptors(np.array([pair]),np.array([references]))
        surf = SimpleNamespace(query=q,ref=ref,rows=[prior])
        pixels = np.array([[quality(p) for p in pair]])
        raw = features(imp,surf,heads,surface["heads"],np.array([prior["ranking_gap"]]),pixels)
        scores,weights = predict(raw,model["state"])
    surface_rows, *_ = surface_predict(surf,surface)
    flag = bool(scores[0]>=model["threshold"])
    prior["experimental_adaptive"] = dict(
        anomaly_score=float(scores[0]),threshold=model["threshold"],flagged=flag,
        research_label=research_label(flag,prior["ambiguous_id"]),
        weights={k:float(v) for k,v in zip(BRANCHES,weights[0])},
        surface_flag=bool(surface_rows[0]["flagged"]),authenticity="undetermined")
    return prior


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--front",type=Path,required=True)
    parser.add_argument("--back",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path,default=MODEL)
    parser.add_argument("--workers",type=int,default=4)
    try:
        print(json.dumps(screen(**vars(parser.parse_args())),indent=2,allow_nan=False))
    except (ValueError,OSError) as error:
        parser.error(str(error))


if __name__=="__main__":
    main()
