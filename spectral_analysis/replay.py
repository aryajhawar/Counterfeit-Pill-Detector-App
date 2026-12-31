"""Re-evaluate the two frozen public NIR models without fitting any parameters."""

import json

import pandas as pd
import torch

from .benchmark import datasets, evaluate
from .models import load_cnn
from .sources import REPORT, verify


def replay():
    torch.set_num_threads(2)
    verify()
    bands, tasks = datasets()
    report = json.loads((REPORT / "held_out.json").read_text())
    for task, frame in tasks.items():
        model, _ = load_cnn(REPORT / f"{task}.npz", bands.astype(float), task)
        results, groups = evaluate(frame, bands, {"cnn": model})
        for key, metrics in results.items():
            if metrics != report[task][key]:
                raise ValueError(f"{task} {key} differs from recorded metrics")
        pd.testing.assert_frame_equal(
            groups, pd.read_csv(REPORT / f"{task}_groups.csv", index_col=0), check_index_type=False
        )
        print(task, results)


if __name__ == "__main__":
    replay()
