"""TODO / draft version of plot_ablation_deltas.py with video mode added.

Same Qwen3-VL-8B conditions as plot_ablation_deltas.py (prompt variants,
no scene desc, thinking, few-shot; Δ vs Prompt A on the prompt-ablation
subset), plus one extra point per dataset:

  Video mode — for each model in VIDEO_PAIRS, video-mode accuracy minus
  image-mode accuracy on the video-subset rows (first N scenarios of the
  full-run order, paired row-for-row, same check as
  print_video_subset_table.py), then the mean of those deltas over models.

The video point has a different baseline (each model's own image-mode run on
the video subset, not Qwen3-VL-8B Prompt A) and covers all five models. Replace
once the other conditions are run for every model.

Writes figures/ablation_deltas_todo.{pdf,png}.
"""

import csv
import os
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = ["clevrer", "craft", "drive-lm", "mtl-aqa"]
DATASET_LABELS = ["CLEVRER", "CRAFT", "Drive-LM", "MTL-AQA"]


def load_csv(path):
    rows = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            rows[row["scenario"]] = row
    return rows


def accuracy(rows, scenarios=None):
    ok = tot = 0
    for scen, row in rows.items():
        if scenarios is not None and scen not in scenarios:
            continue
        gt = row["ground_truth"].strip().lower() == "true"
        ans = row["answer"].strip().lower()
        if ans in ("yes", "true", "1"):
            pred = True
        elif ans in ("no", "false", "0"):
            pred = False
        else:
            continue
        if pred == gt:
            ok += 1
        tot += 1
    return ok / tot if tot else 0.0


def load_baseline_scenarios(ds):
    path = os.path.join(BASE, "results", "prompt-ablation",
                        f"swap_detect_{ds}_qwen3-vl-8b_prompt-a.csv")
    rows = load_csv(path)
    return set(rows.keys()), rows


PROMPT_PATHS = {
    name: {
        ds: os.path.join(BASE, "results", "prompt-ablation",
                         f"swap_detect_{ds}_qwen3-vl-8b_prompt-{ch}.csv")
        for ds in DATASETS
    }
    for name, ch in [("Prompt B", "b"), ("Prompt C", "c"),
                     ("Prompt D", "d"), ("Prompt E", "e")]
}

SIGNAL_CONDITIONS = {
    "No scene desc": {
        "color": "#e07b39", "marker": "D", "size": 80, "zorder": 5,
        "paths": {ds: os.path.join(BASE, "results", "qwen3-vl-8b", "no-scene-desc",
                                   f"swap_detect_{ds}.csv") for ds in DATASETS},
    },
    "Thinking": {
        "color": "#3a9e64", "marker": "s", "size": 80, "zorder": 5,
        "paths": {ds: os.path.join(BASE, "results", "thinking-ablation",
                                   f"swap_detect_{ds}_qwen3-vl-8b-thinking_thinking.csv")
                  for ds in DATASETS},
    },
    # Two in-context examples per query (one swapped, one in order, from two
    # other scenes of the same dataset), as earlier chat turns.
    "Few-shot": {
        "color": "#c2417a", "marker": "P", "size": 90, "zorder": 5,
        "paths": {ds: os.path.join(BASE, "results", "few-shot",
                                   f"swap_detect_{ds}.csv") for ds in DATASETS},
    },
}

# Compute deltas relative to Prompt A (same subset scenarios)
prompt_deltas = {name: [] for name in PROMPT_PATHS}
signal_deltas = {name: [] for name in SIGNAL_CONDITIONS}

for ds in DATASETS:
    scenarios, baseline_rows = load_baseline_scenarios(ds)
    base_acc = accuracy(baseline_rows, scenarios)
    for name, paths in PROMPT_PATHS.items():
        rows = load_csv(paths[ds])
        prompt_deltas[name].append((accuracy(rows, scenarios) - base_acc) * 100)
    for name, cfg in SIGNAL_CONDITIONS.items():
        rows = load_csv(cfg["paths"][ds])
        signal_deltas[name].append((accuracy(rows, scenarios) - base_acc) * 100)

# ── Video mode: mean over models of (video − image) on the video subset ───────
# video-mode results dir -> image-mode results dir
VIDEO_PAIRS = {
    "qwen3-vl-8b-video-dup":   "qwen3-vl-8b",
    "qwen2-5-vl-7b-video-dup": "qwen2-5-vl-7b",
    "intern-vl-3-video":       "intern-vl-3",
    "intern-vl-3-5-video":     "intern-vl-3-5",
    "gemma-4-e4b-video":       "gemma-4-e4b",
}


def _ordered_rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def _correct(row):
    ans = row["answer"].strip().lower()
    if ans not in ("yes", "no"):
        return None
    return (row["ground_truth"].strip() == "True") == (ans == "yes")


def video_delta(vid, img, ds):
    vrows = _ordered_rows(os.path.join(BASE, "results", "video-subset", vid,
                                       f"swap_detect_{ds}.csv"))
    irows = _ordered_rows(os.path.join(BASE, "results", img,
                                       f"swap_detect_{ds}.csv"))[: len(vrows)]
    for v, i in zip(vrows, irows):
        if (v["scenario"], v["ground_truth"]) != (i["scenario"], i["ground_truth"]):
            raise SystemExit(f"row mismatch {vid}/{ds}: {v['scenario']} vs {i['scenario']}")
    pairs = [(ci, cv) for v, i in zip(vrows, irows)
             if (ci := _correct(i)) is not None and (cv := _correct(v)) is not None]
    n = len(pairs)
    return 100 * (sum(cv for _, cv in pairs) - sum(ci for ci, _ in pairs)) / n


video_per_model = {vid: [video_delta(vid, img, ds) for ds in DATASETS]
                   for vid, img in VIDEO_PAIRS.items()}
video_mean = np.mean(list(video_per_model.values()), axis=0)

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 3.5))

x = np.arange(len(DATASETS))
jitter = np.linspace(-0.15, 0.15, len(PROMPT_PATHS))

# Prompt dots — small, grey, semi-transparent
for j, (name, vals) in enumerate(prompt_deltas.items()):
    ax.scatter(x + jitter[j], vals, color="#999999", s=28, alpha=0.6,
               zorder=3, clip_on=False,
               label="Prompt variant" if j == 0 else "_nolegend_")

# Signal dots — large, coloured, on top
for name, cfg in SIGNAL_CONDITIONS.items():
    ax.scatter(x, signal_deltas[name], color=cfg["color"], marker=cfg["marker"],
               s=cfg["size"], zorder=cfg["zorder"], label=name, clip_on=False)

# Video mode — mean over models, own baseline (image mode)
ax.scatter(x, video_mean, color="#3b6fb6", marker="*", s=160, zorder=6,
           label="Video mode", clip_on=False)

ax.text(0.99, 0.99, "TODO: draft", transform=ax.transAxes, ha="right", va="top",
        fontsize=10, color="red", alpha=0.7)

ax.axhline(0, color="black", linewidth=0.8, zorder=2)
ax.set_xticks(x)
ax.set_xticklabels(DATASET_LABELS, fontsize=12)
ax.set_ylabel("Δ Accuracy (pp)", fontsize=13)
ax.tick_params(axis="y", labelsize=12)
ax.yaxis.set_major_locator(ticker.MultipleLocator(5))
ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.6, zorder=0)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=12, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, columnspacing=1.0, handletextpad=0.3)

plt.tight_layout()
out = os.path.join(BASE, "figures", "ablation_deltas_todo.pdf")
os.makedirs(os.path.dirname(out), exist_ok=True)
plt.savefig(out, bbox_inches="tight")
out_png = out.replace(".pdf", ".png")
plt.savefig(out_png, bbox_inches="tight", dpi=150)
print(f"Saved {out}")
print(f"Saved {out_png}")

# Print numbers for reference
print("\nΔ accuracies (pp vs Prompt A):")
print(f"{'':20s}", "  ".join(f"{d:>10s}" for d in DATASET_LABELS))
for name, vals in {**prompt_deltas, **signal_deltas}.items():
    row = "  ".join(f"{v:>+10.1f}" for v in vals)
    print(f"{name:20s}  {row}")

print("\n† Video mode Δ (pp, video − image, video subset):")
for vid, vals in video_per_model.items():
    row = "  ".join(f"{v:>+10.1f}" for v in vals)
    print(f"{vid:20s}  {row}")
row = "  ".join(f"{v:>+10.1f}" for v in video_mean)
print(f"{'mean':20s}  {row}")
