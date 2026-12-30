"""Research-only anomaly screening after two-sided V12 identification."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pill_recognition.models.pair_anomaly import (
    VERSION, combine, components, interior, normalize, pair_features, research_label,
)
from pill_recognition.training.pill_photos import prepare_pair
from pill_recognition.training.screen_features import unlabeled
from pill_recognition.training.anomaly_data import MODEL, dependencies, reference_evidence


def load_model(path):
    model = json.loads(path.read_text())
    if model["version"] != VERSION or model["depends"] != dependencies():
        raise ValueError("Anomaly weights do not match the installed V12 checkpoints and gallery")
    if not 0 < model["threshold"] <= 1:
        raise ValueError("Invalid anomaly threshold")
    return model


def score_pairs(pairs, model, workers):
    batch, query, gallery = unlabeled(pairs, workers, with_embeddings=True)
    winners, gap, discrepancy, limits = reference_evidence(batch)
    pixels = np.array([[interior(p) for p in pair] for pair in pairs])
    x = pair_features(pixels, query, gallery)
    raw = components(model["state"], x, discrepancy, gap)
    z = normalize(raw, model["scalers"])
    scores = combine(z, model["weights"])
    results = []
    for i, score in enumerate(scores):
        flag = bool(score >= model["threshold"])
        weak_id = bool(gap[i] <= limits["min_gap"])
        results.append(dict(
            identified_product=str(winners[i]), runner_up=str(batch[0][i,1]),
            ranking_gap=float(gap[i]), ambiguous_id=weak_id,
            anomaly_score=float(score), threshold=model["threshold"], flagged=flag,
            visual_class="inconsistent" if flag else "consistent",
            research_label=research_label(flag, weak_id),
            evidence=dict(reference_discrepancy=float(discrepancy[i]),
                          aspect_difference=float(x[i,0]), color_difference=float(x[i,1]),
                          shared_reference_penalty=float(x[i,-3])),
            authenticity="undetermined",
            warning="Visual research proxy only. No verification of contents, safety or authenticity."))
    return results


def screen(front, back, checkpoint=MODEL, workers=4):
    if workers < 1:
        raise ValueError("Need at least one worker")
    with TemporaryDirectory() as folder:
        pair = prepare_pair(front, back, folder, set())
        return score_pairs([pair], load_model(checkpoint), workers)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--front", type=Path, required=True)
    parser.add_argument("--back", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=MODEL)
    parser.add_argument("--workers", type=int, default=4)
    try:
        print(json.dumps(screen(**vars(parser.parse_args())), indent=2, allow_nan=False))
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
