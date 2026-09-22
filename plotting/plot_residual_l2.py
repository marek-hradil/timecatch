"""Residual-stream divergence between the YES/NO variant of the same scene,
per decoder layer — computed directly from the raw per-scenario CSV. Three
side-by-side panels: raw L2, scale-normalized relative L2, cosine similarity.

Usage:
  python plotting/plot_residual_l2.py [raw_csv]
"""

import csv
import os
import sys
from collections import defaultdict

import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_RAW = os.path.join(
    BASE, "outputs", "residual_l2_swap_detect_mtl-aqa_qwen3-vl-8b.csv"
)

LINE_COLOR = "#2a78d6"

PANELS = [
    ("l2", "L2 distance", "L2"),
    ("l2_relative", "Relative L2", "L2 / mean(‖h_yes‖, ‖h_no‖)"),
    ("cos_sim", "Cosine similarity", "cos(h_yes, h_no)"),
]


def load_means(path: str) -> dict[int, dict[str, float]]:
    sums: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            layer = int(row["layer"])
            for field, _, _ in PANELS:
                sums[layer][field].append(float(row[field]))

    return {
        layer: {field: sum(vals) / len(vals) for field, vals in by_field.items()}
        for layer, by_field in sums.items()
    }


def main() -> None:
    raw_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_RAW
    means = load_means(raw_path)
    layers = sorted(means)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for ax, (field, title, ylabel) in zip(axes, PANELS):
        ax.plot(
            layers, [means[l][field] for l in layers],
            color=LINE_COLOR, linewidth=2,
        )
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Decoder layer", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.margins(x=0.02)

    plt.tight_layout()

    out_path = os.path.join(BASE, "figures", "residual_l2_swap_detect.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"→ {out_path}")


if __name__ == "__main__":
    main()
