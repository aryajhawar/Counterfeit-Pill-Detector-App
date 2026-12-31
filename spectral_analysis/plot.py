"""Visualize the fixed cross-brand test from the saved group counts."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .sources import REPORT


def main():
    data = pd.read_csv(REPORT / "brand_groups.csv")
    test = json.loads((REPORT / "held_out.json").read_text())["brand"]["cnn"]
    data["added"] = data.label_name.str.extract(r"(\d+) Lactose$")[0].fillna("0").astype(int)
    data["formula"] = np.where(
        data.label_name.str.contains("Regular"), "Regular Strength", "Extra Strength"
    )
    fig, (ax, cm) = plt.subplots(1, 2, figsize=(10, 4.1), gridspec_kw={"width_ratios": [1.5, 1]})
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.19, top=0.74, wspace=0.48)
    fig.text(
        0.045,
        0.9,
        "The CNN missed most 10% dilutions on a new brand",
        fontsize=16,
        weight="bold",
        color="#122c41",
    )
    fig.text(
        0.045,
        0.818,
        "Held-out TopCare formulations  /  801 laboratory scans  /  Repeated scans may share a preparation",
        color="#395365",
        fontsize=10,
    )
    for i, (name, group) in enumerate(data.groupby("formula")):
        group = group.sort_values("added")
        b = ax.bar(
            np.arange(4) + (i - 0.5) * 0.36,
            group.alerts / group.n * 100,
            width=0.35,
            label=name,
            color=["#1f5175", "#108174"][i],
        )
        ax.bar_label(b, fmt="%.0f%%", fontsize=9, padding=2)
    ax.set_xticks(np.arange(4), ["0%", "10%", "50%", "90%"])
    ax.set(
        xlabel="Lactose added",
        ylabel="Scans flagged (%)",
        ylim=(0, 133),
        yticks=[0, 25, 50, 75, 100],
    )
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=9)
    ax.spines[["right", "top"]].set_visible(False)
    matrix = np.array([[test["tn"], test["fp"]], [test["fn"], test["tp"]]])
    cm.imshow([[0, 1], [1, 0]], cmap=matplotlib.colors.ListedColormap(["#dbeee9", "#ffe1d2"]))
    for pos, count in np.ndenumerate(matrix):
        cm.text(
            *pos[::-1],
            str(count),
            ha="center",
            va="center",
            fontsize=18,
            weight="bold",
            color="#122c41",
        )
    cm.set_xticks([0, 1], ["No flag", "Flag"])
    cm.set_yticks([0, 1], ["Unmodified", "Diluted"])
    cm.set_xlabel("CNN decision")
    cm.spines[:].set_visible(False)
    fig.savefig(REPORT / "brand.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
