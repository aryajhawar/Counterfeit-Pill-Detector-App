"""Experimental two-view identification. Requires the local V12 weights and Rx bank."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pill_recognition.training.pill_photos import prepare_pair
from pill_recognition.training.rx_features import (
    ENCODER,
    MultiScaleEncoder,
    compare,
    get_device,
)
from pill_recognition.training.rx_rank import CACHE, DATA, OUT, evidence, setup
from pill_recognition.training.train_rx_rank import CHECKPOINT, digest, score


def identify(front, back):
    setup()
    model = json.loads((OUT / "selected.json").read_text())
    if digest(CHECKPOINT) != model["v12"] or digest(CACHE / "gallery.npz") != model["gallery"]:
        raise ValueError("Rebuild and retrain with matching gallery and weights")
    with TemporaryDirectory() as folder:
        paths = prepare_pair(front, back, folder, set())
        path = Path(folder) / "pair.csv"
        with (DATA / "reference_pairs.csv").open() as refs, path.open("w") as f:
            w = csv.writer(f)
            w.writerow(["front_path", "back_path", "pilltype_id"])
            # The upstream loader expects a gallery ID. Only training uses it for mining.
            w.writerow([*paths, next(csv.DictReader(refs))["pilltype_id"]])
        data, ids, _, prior, local, _, _, points = evidence(path)
        device = get_device()
        net = MultiScaleEncoder(ENCODER).eval().to(device)
        with np.load(CACHE / "gallery.npz") as bank:
            x = compare(
                data.query,
                data.gallery,
                ids,
                local,
                points,
                net,
                device,
                bank["color"],
                bank["detail"],
            )
        pred = score(x, prior, model)[0]
        names = data.gallery.ids[ids[0]]
        return dict(
            v12=names[prior[0].argmax()],
            experimental=names[np.argsort(-pred)[:5]].tolist(),
            authenticity="undetermined",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--front", required=True)
    parser.add_argument("--back", required=True)
    print(json.dumps(identify(**vars(parser.parse_args())), indent=2))
