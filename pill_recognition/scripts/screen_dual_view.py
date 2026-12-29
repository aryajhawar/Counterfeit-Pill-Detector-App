"""Run a two-photo research screen. No photo result certifies authenticity."""
import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from pill_recognition.models.dual_view import PILOT, ROOT, load_classifier, photo
from pill_recognition.training.pill_photos import prepare_pair


@torch.inference_mode()
def screen(front, back, checkpoint):
    with TemporaryDirectory() as folder:
        views = prepare_pair(front, back, folder, set())
        images = [photo(view).unsqueeze(0) for view in views]
    model, task, threshold = load_classifier(checkpoint)
    score = model(*images).item()
    if not math.isfinite(score):
        raise ValueError("Nonfinite logit")
    return dict(task=task, research_class="counterfeit" if score >= threshold else
                ("comparison" if task == PILOT else "genuine"),
                authenticity="undetermined", logit=score, threshold=threshold,
                warning="Experimental image comparison only. Cannot determine contents or safety.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--front", required=True, type=Path)
    parser.add_argument("--back", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "weights/dual_view_pilot.pth")
    args = parser.parse_args()
    torch.set_num_threads(2)
    try:
        print(json.dumps(screen(args.front, args.back, args.checkpoint), indent=2))
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
