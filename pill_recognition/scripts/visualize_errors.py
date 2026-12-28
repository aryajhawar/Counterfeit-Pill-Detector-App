from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]

EVAL_DIR = PROJECT_ROOT / "evaluation"


v2 = pd.read_csv(
    EVAL_DIR / "pill_cnn_metric_v2_results.csv",
    dtype={"correct": "boolean"}
)

v3 = pd.read_csv(
    EVAL_DIR / "pill_cnn_metric_v3_results.csv",
    dtype={"correct": "boolean"}
)

comparison = v2.merge(
    v3,
    on=[
        "query_front_path",
        "query_back_path",
        "actual_pill_id"
    ],
    suffixes=("_v2", "_v3"),
    validate="one_to_one"
)

if len(comparison) != len(v2) or len(comparison) != len(v3):
    raise ValueError("Evaluation query mismatch")

both_correct = comparison[
    comparison["correct_v2"]
    & comparison["correct_v3"]
]

both_wrong = comparison[
    ~comparison["correct_v2"]
    & ~comparison["correct_v3"]
]

improved = comparison[
    ~comparison["correct_v2"]
    & comparison["correct_v3"]
]

regressions = comparison[
    comparison["correct_v2"]
    & ~comparison["correct_v3"]
]


print("=== V2 VS V3 COMPARISON ===")

print("Correct in both:", len(both_correct))

print("Incorrect in both:", len(both_wrong))

print("Improved in V3:", len(improved))

print("Regressed in V3:", len(regressions))

examples = regressions.sample(
    n=min(4, len(regressions)),
    random_state=42
)

if examples.empty:
    raise ValueError("No regression examples found")

def show_image(ax, relative_path, title):

    image_path = PROJECT_ROOT / relative_path

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    ax.imshow(image)

    ax.set_title(title, fontsize=9)

    ax.axis("off")


fig, axes = plt.subplots(
    len(examples),
    6,
    figsize=(20, 3.5 * len(examples)),
    squeeze=False
)


for i, (_, row) in enumerate(examples.iterrows()):

    actual_id = row["actual_pill_id"]

    predicted_id = row["predicted_pill_id_v3"]

    show_image(
        axes[i, 0],
        row["query_front_path"],
        f"Query Front\n{actual_id}"
    )

    show_image(
        axes[i, 1],
        row["query_back_path"],
        "Query Back"
    )

    show_image(
        axes[i, 2],
        row["actual_front_path_v3"],
        f"Correct Front\n{actual_id}"
    )

    show_image(
        axes[i, 3],
        row["actual_back_path_v3"],
        f"Correct Back\nScore: {row['actual_similarity_v3']:.3f}"
    )

    show_image(
        axes[i, 4],
        row["predicted_front_path_v3"],
        f"Incorrect Front\n{predicted_id}"
    )

    show_image(
        axes[i, 5],
        row["predicted_back_path_v3"],
        f"Incorrect Back\nScore: {row['predicted_similarity_v3']:.3f}"
    )


fig.suptitle(
    "Recognition Regressions: V2 Correct, V3 Incorrect",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout(rect=(0, 0, 1, 0.95))

plt.show()