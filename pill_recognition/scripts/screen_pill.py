"""Research screen for two centered pill crops using frozen V12 features."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from pill_recognition.models.authenticity import (
    AUTH_TASK, VISUAL_TASK, load_head, authenticity_decision, authenticity_features, visual_decision,
)
from pill_recognition.training.pill_photos import prepare_pair
from pill_recognition.training.screen_features import DATA, VISUAL, fingerprint, unlabeled


@torch.no_grad()
def screen(front, back, claim=None, auth_checkpoint=None, workers=4):
    if workers < 1:
        raise ValueError("Need at least one worker")
    with TemporaryDirectory() as folder:
        pair = prepare_pair(front, back, folder, set())
        ids, gaps, x = unlabeled([pair], workers)
    depends = fingerprint()
    visual, limits = load_head(VISUAL, VISUAL_TASK, depends, x.shape[-1])
    discrepancy = visual(x[:, 0]).item()
    status, reason = visual_decision(ids[0, 0], gaps[0], discrepancy, limits, claim)
    if claim is not None:
        with (DATA / "reference_gallery.csv").open() as f:
            if not any(row["pilltype_id"] == claim for row in csv.DictReader(f)):
                status, reason = "inconclusive", "Claimed product is outside the reference gallery."
    result = dict(visual_screen=status, reason=reason, claim=claim, top_two_ids=ids[0, :2].tolist(),
                  ranking_gap=float(gaps[0]), discrepancy=discrepancy,
                  authenticity_prediction="undetermined",
                  limitation="Research only. Photos cannot verify authenticity, contents or safety.")
    if auth_checkpoint is not None:
        features = authenticity_features(x, gaps)
        auth_deps = {**depends, VISUAL.name: hashlib.sha256(VISUAL.read_bytes()).hexdigest()}
        model, threshold = load_head(auth_checkpoint, AUTH_TASK, auth_deps, features.shape[-1])
        score = model(features).item()
        result["authenticity_prediction"] = authenticity_decision(status, score, threshold)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--front", type=Path, required=True)
    parser.add_argument("--back", type=Path, required=True)
    parser.add_argument("--claim", help="Optional ePillID pilltype_id")
    parser.add_argument("--auth-checkpoint", type=Path, help="Head fitted on independently verified pairs")
    parser.add_argument("--workers", type=int, default=4)
    try:
        print(json.dumps(screen(**vars(parser.parse_args())), indent=2, allow_nan=False))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
