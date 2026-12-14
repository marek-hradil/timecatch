"""Pooled exact McNemar test: each Qwen3-VL-8B swap_detect ablation vs. its baseline.

One test per condition, pooled over the four datasets: the per-item outcome
vectors of all datasets are concatenated and a single exact McNemar test is run
on the pooled discordant counts. Pooling discordant counts is the same as a
stratified McNemar (sum of per-dataset discordant pairs), so a dataset never
pairs with another dataset's items. Larger datasets carry more weight.

Pairing: an item enters only if the same (scenario, ground_truth) appears in
both runs and both answers parse as yes/no. Matching on scenario name alone is
not enough: the no-scene-desc run uses the full-run swap labels, which differ
from the prompt-ablation subset for about half the scenarios.

Baselines:
  Prompts B-E, thinking, few-shot  vs  Prompt A (prompt-ablation subset)
  No scene desc                    vs  main run (row-identical full datasets)

Holm correction across the conditions in the family.

Usage:
  python plotting/mcnemar_ablations.py
"""
import csv
import os

from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = ["clevrer", "craft", "drive-lm", "mtl-aqa"]
R = os.path.join(BASE, "results")


def prompt_path(ch):
    return lambda ds: os.path.join(R, "prompt-ablation",
                                   f"swap_detect_{ds}_qwen3-vl-8b_prompt-{ch}.csv")


MAIN = lambda ds: os.path.join(R, "qwen3-vl-8b", f"swap_detect_{ds}.csv")  # noqa: E731

# (label, variant path fn, baseline path fn)
CONDITIONS = [
    ("Prompt B", prompt_path("b"), prompt_path("a")),
    ("Prompt C", prompt_path("c"), prompt_path("a")),
    ("Prompt D", prompt_path("d"), prompt_path("a")),
    ("Prompt E", prompt_path("e"), prompt_path("a")),
    ("Few-shot", lambda ds: os.path.join(R, "few-shot", f"swap_detect_{ds}.csv"),
     prompt_path("a")),
    ("Thinking", lambda ds: os.path.join(
        R, "thinking-ablation", f"swap_detect_{ds}_qwen3-vl-8b-thinking_thinking.csv"),
     prompt_path("a")),
    ("No scene desc", lambda ds: os.path.join(
        R, "qwen3-vl-8b", "no-scene-desc", f"swap_detect_{ds}.csv"), MAIN),
]


def outcomes(path):
    """{(scenario, ground_truth): correct}, unparseable answers dropped."""
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            ans = r["answer"].strip().lower()
            if ans not in ("yes", "no"):
                continue
            gt = r["ground_truth"].strip()
            out[(r["scenario"], gt)] = (gt == "True") == (ans == "yes")
    return out


def main():
    results = []
    for label, var_fn, base_fn in CONDITIONS:
        b10 = b01 = both = neither = 0  # b10: baseline right, variant wrong
        per_ds = []
        for ds in DATASETS:
            if not (os.path.exists(var_fn(ds)) and os.path.exists(base_fn(ds))):
                per_ds.append(f"{ds}:missing")
                continue
            v, b = outcomes(var_fn(ds)), outcomes(base_fn(ds))
            keys = v.keys() & b.keys()
            per_ds.append(f"{ds}:{len(keys)}")
            for k in keys:
                if b[k] and v[k]:
                    both += 1
                elif b[k]:
                    b10 += 1
                elif v[k]:
                    b01 += 1
                else:
                    neither += 1
        n = both + b10 + b01 + neither
        p = mcnemar([[both, b10], [b01, neither]], exact=True).pvalue
        base_acc = 100 * (both + b10) / n
        var_acc = 100 * (both + b01) / n
        results.append((label, n, base_acc, var_acc, b10, b01, p, per_ds))

    p_holm = multipletests([r[6] for r in results], method="holm")[1]

    print(f"{'Condition':<15}{'n':>6}{'base%':>8}{'var%':>8}{'Δpp':>7}"
          f"{'b→v lost':>10}{'b→v won':>9}{'p':>10}{'p_holm':>10}  paired n per dataset")
    for (label, n, ba, va, b10, b01, p, per_ds), ph in zip(results, p_holm):
        sig = "***" if ph < .001 else "**" if ph < .01 else "*" if ph < .05 else ""
        print(f"{label:<15}{n:>6}{ba:>8.1f}{va:>8.1f}{va - ba:>+7.1f}{b10:>10}{b01:>9}"
              f"{p:>10.2g}{ph:>10.2g} {sig:<3} {' '.join(per_ds)}")


if __name__ == "__main__":
    main()
