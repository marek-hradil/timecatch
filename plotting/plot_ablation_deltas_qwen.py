"""Ablation deltas for Qwen3-VL-8B (temporal detection) on the aligned limit-500 subset.

Every cell uses the first 500 scenarios of the full-run order (all 338 for
MTL-AQA), paired row for row.

Baselines, each from the same run environment as the condition:
  Prompt B–E, Thinking (budget 1024), Few-shot -> Prompt A, results/ablation-subset/ (Runpod)
  No scene desc                              -> image-mode full run, results/qwen3-vl-8b/ (cluster)
  Video mode                                 -> image-mode full run, results/qwen3-vl-8b/ (cluster)

Missing result files (e.g. a run still in progress) are left out of the plot.
Writes figures/ablation_deltas_qwen.{pdf,png,csv}.
"""

import csv
import os

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "results")
SUB = os.path.join(RES, "ablation-subset")
DATASETS = ["clevrer", "craft", "drive-lm", "mtl-aqa"]
DATASET_LABELS = ["CLEVRER", "CRAFT", "Drive-LM", "MTL-AQA"]
LIMIT = 500


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))[:LIMIT]


def correct(row):
    ans = row["answer"].strip().lower()
    if ans not in ("yes", "no"):
        return None
    return (row["ground_truth"].strip() == "True") == (ans == "yes")


def delta(cond_path, base_path):
    """Paired Δ accuracy in pp; None if the condition file does not exist yet."""
    if not os.path.exists(cond_path):
        return None, 0
    c, b = rows(cond_path), rows(base_path)
    if len(c) != len(b):
        raise SystemExit(f"length mismatch: {cond_path} ({len(c)}) vs {base_path} ({len(b)})")
    for x, y in zip(c, b):
        if (x["scenario"], x["ground_truth"]) != (y["scenario"], y["ground_truth"]):
            raise SystemExit(f"row mismatch {cond_path}: {x['scenario']} vs {y['scenario']}")
    pairs = [(cb, cc) for x, y in zip(c, b)
             if (cc := correct(x)) is not None and (cb := correct(y)) is not None]
    n = len(pairs)
    return 100 * (sum(cc for _, cc in pairs) - sum(cb for cb, _ in pairs)) / n, n


def pod_a(ds):
    return os.path.join(SUB, f"swap_detect_{ds}_qwen3-vl-8b_prompt-a.csv")


def full_run(ds):
    return os.path.join(RES, "qwen3-vl-8b", f"swap_detect_{ds}.csv")


PROMPTS = {f"Prompt {ch.upper()}": {
    ds: (os.path.join(SUB, f"swap_detect_{ds}_qwen3-vl-8b_prompt-{ch}.csv"), pod_a(ds))
    for ds in DATASETS} for ch in "bcde"}

SIGNALS = {
    "No scene desc": dict(color="#e07b39", marker="D", size=80, baseline="image-mode full run", pairs={
        ds: (os.path.join(RES, "qwen3-vl-8b", "no-scene-desc", f"swap_detect_{ds}.csv"), full_run(ds))
        for ds in DATASETS}),
    "Thinking": dict(color="#3a9e64", marker="s", size=80, baseline="Prompt A (pod)", pairs={
        ds: (os.path.join(SUB, f"swap_detect_{ds}_qwen3-vl-8b-thinking_thinking.csv"), pod_a(ds))
        for ds in DATASETS}),
    "Few-shot": dict(color="#c2417a", marker="P", size=90, baseline="Prompt A (pod)", pairs={
        ds: (os.path.join(SUB, f"swap_detect_{ds}_qwen3-vl-8b_few-shot.csv"), pod_a(ds))
        for ds in DATASETS}),
    "Video mode": dict(color="#3b6fb6", marker="*", size=160, baseline="image-mode full run", pairs={
        ds: (os.path.join(RES, "video-subset", "qwen3-vl-8b-video-dup", f"swap_detect_{ds}.csv"), full_run(ds))
        for ds in DATASETS}),
}

prompt_d = {k: [delta(*v[ds]) for ds in DATASETS] for k, v in PROMPTS.items()}
signal_d = {k: [delta(*v["pairs"][ds]) for ds in DATASETS] for k, v in SIGNALS.items()}

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 3.5))
x = np.arange(len(DATASETS))
jitter = np.linspace(-0.15, 0.15, len(PROMPTS))


def pts(vals, xs):
    keep = [(xi, d) for xi, (d, _) in zip(xs, vals) if d is not None]
    return [k[0] for k in keep], [k[1] for k in keep]


for j, (name, vals) in enumerate(prompt_d.items()):
    ax.scatter(*pts(vals, x + jitter[j]), color="#999999", s=28, alpha=0.6, zorder=3,
               clip_on=False, label="Prompt variant" if j == 0 else "_nolegend_")
for name, cfg in SIGNALS.items():
    ax.scatter(*pts(signal_d[name], x), color=cfg["color"], marker=cfg["marker"],
               s=cfg["size"], zorder=5, label=name, clip_on=False)

ax.axhline(0, color="black", linewidth=0.8, zorder=2)
ax.set_xticks(x)
ax.set_xticklabels(DATASET_LABELS, fontsize=12)
ax.set_ylabel("Δ Accuracy (pp)", fontsize=13)
ax.tick_params(axis="y", labelsize=12)
ax.yaxis.set_major_locator(ticker.MultipleLocator(5))
ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.6, zorder=0)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=12, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12),
          ncol=3, columnspacing=1.0, handletextpad=0.3)
plt.tight_layout()

out = os.path.join(BASE, "figures", "ablation_deltas_qwen.pdf")
os.makedirs(os.path.dirname(out), exist_ok=True)
plt.savefig(out, bbox_inches="tight")
plt.savefig(out.replace(".pdf", ".png"), bbox_inches="tight", dpi=150)
print(f"Saved {out} (+ .png)")

fmt = lambda d: f"{'—':>8s}" if d[0] is None else f"{d[0]:>+8.1f}"
print(f"\n{'Δ pp (n)':16s}" + "".join(f"{l:>10s}" for l in DATASET_LABELS))
for name, vals in {**prompt_d, **signal_d}.items():
    print(f"{name:16s}" + "".join(f"{fmt(d)}{'':2s}" for d in vals))

out_csv = out.replace(".pdf", ".csv")
with open(out_csv, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["condition", "baseline", *DATASETS, *(f"n_{ds}" for ds in DATASETS)])
    for name, vals in prompt_d.items():
        w.writerow([name, "Prompt A (pod)", *("" if d is None else f"{d:.1f}" for d, _ in vals),
                    *(n for _, n in vals)])
    for name, vals in signal_d.items():
        w.writerow([name, SIGNALS[name]["baseline"], *("" if d is None else f"{d:.1f}" for d, _ in vals),
                    *(n for _, n in vals)])
print(f"Saved {out_csv}")
