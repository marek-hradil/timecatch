"""Significance of each adaptation in the TODO ablation-deltas figure.

For each condition: paired one-sided exact McNemar test (H1: the adaptation
gives more correct answers than its baseline), pooling items across all four
datasets, plus per-dataset two-sided p-values. Holm correction across the
conditions' pooled tests. Items where either answer fails to parse are dropped.

Pairing (an item = same scenario AND same ground truth in both runs):
  Prompt B–E, Few-shot, Thinking  vs  Qwen3-VL-8B Prompt A (n=200 subset).
  No scene desc                   vs  Qwen3-VL-8B full run with scene desc.
      (The n=200 subset and the full run swap different scenes; on the
      Prompt A scenes only ~50% share ground truth with the full run, so
      Prompt A is not a paired baseline for this condition.)
  Thinking, DriveLM               no paired baseline (n=100 run, different
      sample); left out of the pooled test, reported unpaired (Fisher).
  Video mode                      vs  each model's image-mode run on the
      video subset, pooled over models and datasets.

Usage:
  python plotting/test_ablation_deltas_todo.py
"""

import csv
import os

from scipy.stats import binomtest, fisher_exact
from statsmodels.stats.multitest import multipletests

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = ["clevrer", "craft", "drive-lm", "mtl-aqa"]
LABELS = {"clevrer": "CLEVRER", "craft": "CRAFT", "drive-lm": "Drive-LM", "mtl-aqa": "MTL-AQA"}
R = lambda *p: os.path.join(BASE, "results", *p)  # noqa: E731

VIDEO_PAIRS = {
    "qwen3-vl-8b-video-dup":   "qwen3-vl-8b",
    "qwen2-5-vl-7b-video-dup": "qwen2-5-vl-7b",
    "intern-vl-3-video":       "intern-vl-3",
    "intern-vl-3-5-video":     "intern-vl-3-5",
    "gemma-4-e4b-video":       "gemma-4-e4b",
}


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def correct(row):
    a = row["answer"].strip().lower()
    if a in ("yes", "true", "1"):
        pred = True
    elif a in ("no", "false", "0"):
        pred = False
    else:
        return None
    return pred == (row["ground_truth"].strip().lower() == "true")


def pair_by_name(base_path, cond_path):
    """(base_correct, cond_correct) for scenarios present in both with equal GT."""
    base = {r["scenario"]: r for r in rows(base_path)}
    out = []
    for r in rows(cond_path):
        b = base.get(r["scenario"])
        if b is None or b["ground_truth"] != r["ground_truth"]:
            continue
        cb, cc = correct(b), correct(r)
        if cb is not None and cc is not None:
            out.append((cb, cc))
    return out


def pair_by_order(base_path, cond_path):
    """Video subset: rows 1..N of the full run, checked row by row."""
    cond = rows(cond_path)
    base = rows(base_path)[: len(cond)]
    out = []
    for b, c in zip(base, cond):
        if (b["scenario"], b["ground_truth"]) != (c["scenario"], c["ground_truth"]):
            raise SystemExit(f"row mismatch {cond_path}: {c['scenario']}")
        cb, cc = correct(b), correct(c)
        if cb is not None and cc is not None:
            out.append((cb, cc))
    return out


def mcnemar(pairs, alternative):
    b = sum(cb and not cc for cb, cc in pairs)  # base right, cond wrong
    c = sum(cc and not cb for cb, cc in pairs)  # cond right, base wrong
    p = binomtest(c, b + c, 0.5, alternative=alternative).pvalue if b + c else 1.0
    return b, c, p


def delta(pairs):
    return 100 * (sum(cc for _, cc in pairs) - sum(cb for cb, _ in pairs)) / len(pairs)


prompt_a = lambda ds: R("prompt-ablation", f"swap_detect_{ds}_qwen3-vl-8b_prompt-a.csv")  # noqa: E731

# condition -> {dataset: list of (base_correct, cond_correct)}
conditions = {}
for ch in "bcde":
    conditions[f"Prompt {ch.upper()}"] = {
        ds: pair_by_name(prompt_a(ds), R("prompt-ablation", f"swap_detect_{ds}_qwen3-vl-8b_prompt-{ch}.csv"))
        for ds in DATASETS}
conditions["No scene desc"] = {
    ds: pair_by_name(R("qwen3-vl-8b", f"swap_detect_{ds}.csv"),
                     R("qwen3-vl-8b", "no-scene-desc", f"swap_detect_{ds}.csv"))
    for ds in DATASETS}
conditions["Thinking"] = {
    ds: pair_by_name(prompt_a(ds), R("thinking-ablation", f"swap_detect_{ds}_qwen3-vl-8b-thinking_thinking.csv"))
    for ds in DATASETS if ds != "drive-lm"}
conditions["Few-shot"] = {
    ds: pair_by_name(prompt_a(ds), R("few-shot", f"swap_detect_{ds}.csv")) for ds in DATASETS}
conditions["Video mode"] = {
    ds: [p for vid, img in VIDEO_PAIRS.items()
         for p in pair_by_order(R(img, f"swap_detect_{ds}.csv"),
                                R("video-subset", vid, f"swap_detect_{ds}.csv"))]
    for ds in DATASETS}

# ── Pooled one-sided tests + Holm ─────────────────────────────────────────────
names = list(conditions)
pooled = {}
for name in names:
    allp = [p for v in conditions[name].values() for p in v]
    pooled[name] = (len(allp), delta(allp), *mcnemar(allp, "greater"))
holm = multipletests([pooled[n][4] for n in names], method="holm")[1]

hdr = f"{'Condition':<15}{'n':>7}{'Δ pp':>7}{'b':>6}{'c':>6}{'p (1-sided)':>13}{'p Holm':>9}  " + \
      "".join(f"{LABELS[d]:>17}" for d in DATASETS)
print("Pooled across datasets: H1 = adaptation improves accuracy. Per-dataset: Δ pp (two-sided p).")
print("b = baseline right & adaptation wrong, c = adaptation right & baseline wrong.\n")
print(hdr)
print("-" * len(hdr))
for name, ph in zip(names, holm):
    n, d, b, c, p = pooled[name]
    per = ""
    for ds in DATASETS:
        if ds not in conditions[name]:
            per += f"{'—':>17}"
            continue
        prs = conditions[name][ds]
        per += f"{delta(prs):>+8.1f} (p={mcnemar(prs, 'two-sided')[2]:.3f})".rjust(17)
    star = " *" if ph < 0.05 else ""
    print(f"{name:<15}{n:>7}{d:>+7.1f}{b:>6}{c:>6}{p:>13.4f}{ph:>9.4f}{star}  {per}")

# ── Thinking on DriveLM: unpaired ─────────────────────────────────────────────
t = [x for x in map(correct, rows(R("thinking-ablation", "swap_detect_drive-lm_qwen3-vl-8b-thinking_thinking.csv"))) if x is not None]
a = [x for x in map(correct, rows(prompt_a("drive-lm"))) if x is not None]
_, p = fisher_exact([[sum(t), len(t) - sum(t)], [sum(a), len(a) - sum(a)]], alternative="greater")
print(f"\nThinking, Drive-LM (unpaired, Fisher one-sided): "
      f"{100*sum(t)/len(t):.1f}% (n={len(t)}) vs Prompt A {100*sum(a)/len(a):.1f}% (n={len(a)}), p={p:.3f}")

print("\nVideo mode per model (pooled over datasets, one-sided):")
for vid, img in VIDEO_PAIRS.items():
    prs = [p for ds in DATASETS for p in pair_by_order(R(img, f"swap_detect_{ds}.csv"),
                                                      R("video-subset", vid, f"swap_detect_{ds}.csv"))]
    b, c, p = mcnemar(prs, "greater")
    print(f"  {vid:<25} n={len(prs):>5}  Δ={delta(prs):+5.1f} pp  b={b:>4} c={c:>4}  p={p:.4f}")
