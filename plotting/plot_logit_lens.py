"""Logit-lens trajectory: per-layer mean P(yes) / P(no) for Qwen3-VL on swap
detection, computed directly from the raw per-scenario CSV (no summary file
needed). Three side-by-side panels: swap present, no swap, and both combined.

Usage:
  python plotting/plot_logit_lens.py [raw_csv]
"""

import csv
import os
import sys
from collections import defaultdict

import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_RAW = os.path.join(
    BASE, "outputs", "logit_lens_swap_detect_mtl-aqa_qwen3-vl-8b.csv"
)

YES_COLOR = "#2a78d6"
NO_COLOR = "#eb6834"

PANELS = [
    ("True", "GT: swap present"),
    ("False", "GT: no swap"),
    (None, "All scenarios"),
]


def load_means(path: str) -> dict:
    sums = {key: defaultdict(lambda: {"p_yes": [], "p_no": []}) for key, _ in PANELS}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            layer = int(row["layer"])
            p_yes = float(row["p_yes"])
            p_no = float(row["p_no"])
            for key in (row["ground_truth"], None):
                sums[key][layer]["p_yes"].append(p_yes)
                sums[key][layer]["p_no"].append(p_no)

    means = {}
    for key, by_layer in sums.items():
        means[key] = {
            layer: {
                "p_yes": sum(v["p_yes"]) / len(v["p_yes"]),
                "p_no": sum(v["p_no"]) / len(v["p_no"]),
            }
            for layer, v in by_layer.items()
        }
    return means


def main() -> None:
    raw_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_RAW
    means = load_means(raw_path)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5), sharey=True)
    for ax, (key, title) in zip(axes, PANELS):
        layers = sorted(means[key])
        ax.plot(
            layers, [means[key][l]["p_yes"] for l in layers],
            color=YES_COLOR, linewidth=2, label="P(yes)",
        )
        ax.plot(
            layers, [means[key][l]["p_no"] for l in layers],
            color=NO_COLOR, linewidth=2, label="P(no)",
        )
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Decoder layer", fontsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.margins(x=0.02)

    axes[0].set_ylabel("Mean probability", fontsize=11)
    axes[0].legend(fontsize=9, frameon=True, loc="upper left")
    plt.tight_layout()

    out_path = os.path.join(BASE, "figures", "logit_lens_swap_detect_yesno.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"→ {out_path}")


if __name__ == "__main__":
    main()
