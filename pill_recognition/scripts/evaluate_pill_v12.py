"""Evaluate a frozen V12 model against V11 with all reference IDs."""
import numpy as np
import torch

from pill_recognition.models.pill_matcher_v10 import rerank
from pill_recognition.models.pill_matcher_v12 import PrintMatcher
from pill_recognition.scripts.evaluate_pill_v11 import evaluate, scored_candidates
from pill_recognition.training.train_pill_v12 import mix, predict as predict_faces
from pill_recognition.training.v12_features import CHECKPOINT, dependencies, features, keypoints


def load_matcher(checkpoint=CHECKPOINT):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if ck["depends"] != dependencies():
        raise ValueError("Upstream weights differ from V12 training")
    model = PrintMatcher()
    model.load_state_dict(ck["model"])
    return model.eval(), ck["mix"]


def evidence(csv_path, checkpoint=CHECKPOINT, workers=4):
    """Return the same per-candidate evidence for retrieval and two-sided screening."""
    model, params = load_matcher(checkpoint)
    data, head, _, prior = scored_candidates(csv_path, workers=workers)
    local = features(data, head, workers)
    printed, color = predict_faces(model, local)
    points = keypoints(data, head, workers)
    final = mix(prior, printed, color, points, **params)
    return data, head, prior, final, local, printed, color, points


def predict(csv_path, checkpoint=CHECKPOINT, workers=4):
    data, head, prior, final, *_ = evidence(csv_path, checkpoint, workers)
    gap = np.diff(np.sort(final, axis=1)[:, -2:], axis=1).ravel()
    return data, rerank(head, prior), rerank(head, final), gap


def main():
    evaluate(predict, CHECKPOINT, "v11", "v12", __doc__)


if __name__ == "__main__":
    main()
