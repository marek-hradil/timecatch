"""Temporal localization outcomes by LPIPS distance of the swapped pair.

Combines the LPIPS-bin analysis (plot_lpips_bins.py) and the position-bias
analysis (plot_localize_heatmap.py) into one figure, using only the
swap_localize results, where every sample contains a real swap.

Each bar = one LPIPS bin, stacked into mutually exclusive outcomes (sum 100%):
  correct          predicted pair == true pair, true pair not at position 2
  correct at pos 2 predicted pair == true pair == (2,3); indistinguishable
                   from the position-2 bias, so shown separately
  position 2       wrong, predicted pair starts at frame 2 (the bias)
  near-miss    wrong, off by one position (excluding position-2 predictions)
  other        any other wrong or unparseable answer

Marker per bar: chance accuracy, the mean of 1/(n-1) over the bin's samples
(depends on sequence length, so it varies by bin). The uniform-guessing
position-2 rate is printed to stdout only.

Usage:
  python plotting/plot_lpips_localize_outcomes.py [results/<model-dir>] [label]
"""
import csv
import os
import sys
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_localize_heatmap import parse_pair

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = ["clevrer", "craft", "drive-lm", "mtl-aqa"]
SYNTHETIC = {"clevrer", "craft"}
EDGES = np.round(np.arange(0.0, 0.9 + 1e-9, 0.1), 1)  # 0.0–0.9, same as Fig. 6
MIN_BIN_SIZE = 5

OUTCOMES = ["correct", "correct2", "pos2", "near", "other"]
LABELS = {
    "correct": "Correct",
    "correct2": "Correct, true position 2",
    "pos2":    "Predicted position 2",
    "near":    "Near-miss (±1)",
    "other":   "Other error",
}
COLORS = {
    "correct": "#4c72b0",
    "correct2": "#8fa9d6",
    "pos2":    "#dd8452",
    "near":    "#ccb974",
    "other":   "#d0d0d0",
}


def classify(true_pos: int, pred: tuple[int, int] | None) -> str:
    if pred is None:
        return "other"
    pred_pos = min(pred)
    if pred_pos == true_pos and max(pred) == true_pos + 1:
        return "correct2" if true_pos == 2 else "correct"
    if pred_pos == 2:
        return "pos2"
    if abs(pred_pos - true_pos) == 1:
        return "near"
    return "other"


def load_rows(model_dir: str) -> list[dict]:
    rows = []
    for ds in DATASETS:
        path = os.path.join(BASE, model_dir, f"swap_localize_{ds}.csv")
        if not os.path.exists(path):
            continue
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                lv = r.get("lpips", "").strip()
                gt = parse_pair(r["ground_truth"])
                if not lv or gt is None:
                    continue
                n = int(r["seq_len"])
                true_pos = gt[0] + 1  # ground truth is 0-based, answers 1-based
                rows.append({
                    "ds": ds,
                    "lpips": float(lv),
                    "n": n,
                    "true_pos": true_pos,
                    "outcome": classify(true_pos, parse_pair(r["answer"])),
                })
    return rows


def bin_rows(rows: list[dict]) -> list[tuple[str, list[dict]]]:
    out = []
    for i in range(len(EDGES) - 1):
        lo, hi = EDGES[i], EDGES[i + 1]
        last = i == len(EDGES) - 2
        sel = [r for r in rows if lo <= r["lpips"] < hi or (last and r["lpips"] >= hi)]
        if len(sel) >= MIN_BIN_SIZE:
            out.append((f"{lo:.1f}–{hi:.1f}", sel))
    return out


def main() -> None:
    model_dir = sys.argv[1] if len(sys.argv) > 1 else "results/qwen3-vl-8b"
    label = sys.argv[2] if len(sys.argv) > 2 else "Qwen3-VL-8B"
    rows = load_rows(model_dir)
    if not rows:
        sys.exit(f"No swap_localize rows with an lpips column under {model_dir}")

    bins = bin_rows(rows)
    x = np.arange(len(bins))
    fracs = {o: np.zeros(len(bins)) for o in OUTCOMES}
    chance = np.zeros(len(bins))
    uniform_pos2 = np.zeros(len(bins))
    synth_share = np.zeros(len(bins))

    print(f"{label}: {len(rows)} samples")
    print(f"{'bin':<9}{'n':>6}{'synth%':>8}{'acc%':>7}{'acc_not2%':>10}{'chance%':>9}{'pos2%':>7}{'unif_pos2%':>11}")
    for j, (lbl, sel) in enumerate(bins):
        c = Counter(r["outcome"] for r in sel)
        for o in OUTCOMES:
            fracs[o][j] = 100 * c[o] / len(sel)
        chance[j] = 100 * np.mean([1 / (r["n"] - 1) for r in sel])
        uniform_pos2[j] = 100 * np.mean([1 / (r["n"] - 1) for r in sel])
        synth_share[j] = 100 * np.mean([r["ds"] in SYNTHETIC for r in sel])
        print(f"{lbl:<9}{len(sel):>6}{synth_share[j]:>8.0f}{fracs['correct'][j] + fracs['correct2'][j]:>7.1f}{fracs['correct'][j]:>10.1f}"
              f"{chance[j]:>9.1f}{fracs['pos2'][j] + fracs['correct2'][j]:>7.1f}{uniform_pos2[j]:>11.1f}")

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    bottom = np.zeros(len(bins))
    width = 0.75
    for o in OUTCOMES:
        ax.bar(x, fracs[o], width, bottom=bottom, color=COLORS[o],
               edgecolor="white", linewidth=0.6, label=LABELS[o])
        bottom += fracs[o]

    half = width / 2
    ax.hlines(chance, x - half, x + half, colors="black", linewidth=1.6,
              label="Chance accuracy")

    for j, (_, sel) in enumerate(bins):
        ax.text(x[j], 101.5, str(len(sel)), ha="center", va="bottom",
                fontsize=8, color="#555555")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in bins], rotation=35, ha="right", fontsize=10)
    ax.set_ylim(0, 108)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Share of predictions (%)", fontsize=12)
    ax.set_xlabel("LPIPS distance between swapped frames", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=3, fontsize=9,
              frameon=False)

    os.makedirs(os.path.join(BASE, "figures"), exist_ok=True)
    slug = os.path.basename(model_dir.rstrip("/"))
    for ext in ("png", "pdf"):
        out = os.path.join(BASE, "figures", f"lpips_localize_outcomes_{slug}.{ext}")
        plt.savefig(out, dpi=200, bbox_inches="tight")
        print(f"→ {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
