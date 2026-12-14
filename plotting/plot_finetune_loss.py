"""Loss curves for the Qwen3-VL-8B LoRA run (CLEVRER train split): training
loss (logged every 10 steps) and ms-swift's internal 5% validation loss
(every 48 steps), log scale. Styled like the timecatch plotting scripts
(seaborn "deep" colors, dashed y-grid, framed legend).

Reads results/finetune/qwen3-vl-8b-lora/logging.jsonl.
Writes figures/finetune_loss.pdf (+ .png).
"""

import json
import os

import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# ms-swift log copied from timeadjust checkpoints/qwen3-vl-8b-lora-swap-detect-clevrer/v0-20261013-113923
LOG = "results/finetune/qwen3-vl-8b-lora/logging.jsonl"
TRAIN_COLOR = "#dd8452"   # timecatch plotting/colors.py MODEL_PALETTE[1]
VAL_COLOR = "#4c72b0"     # MODEL_PALETTE[0]


def load_log():
    train, val = [], []
    with open(os.path.join(BASE, LOG)) as f:
        for line in f:
            r = json.loads(line)
            step = r.get("global_step/max_steps", "")
            if not step or "/" not in step:
                continue
            s = int(step.split("/")[0])
            if "loss" in r:
                train.append((s, r["loss"]))
            if "eval_loss" in r:
                val.append((s, r["eval_loss"]))
    return train, val


def main():
    train, val = load_log()
    fig, ax = plt.subplots(figsize=(6, 3.5))

    ax.plot(*zip(*train), color=TRAIN_COLOR, linewidth=1.5, label="Training")
    ax.plot(*zip(*val), color=VAL_COLOR, linewidth=2, marker="o", markersize=5, label="Validation")

    ax.set_yscale("log")
    ax.set_xlim(0, 720)
    ax.set_xticks([0, 238, 476, 714])
    ax.set_xlabel("Training step", fontsize=13)
    ax.set_ylabel("Loss", fontsize=13)
    ax.tick_params(axis="both", labelsize=12)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=12, loc="lower left", frameon=True)

    plt.tight_layout()
    out = os.path.join(BASE, "figures", "finetune_loss")
    plt.savefig(out + ".pdf", bbox_inches="tight")
    plt.savefig(out + ".png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {out}.pdf / .png")


if __name__ == "__main__":
    main()
