"""Accuracy table from results/knockout-patching/unified_knockout_patching_clevrer.csv, printed
as plain text and as the LaTeX body of tab:knockout_patching.

Prediction = yes if p_yes > p_no; accuracy over all (swapped + unswapped)
inputs."""

import csv
import sys
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else "results/knockout-patching/unified_knockout_patching_clevrer.csv"
ok, n = defaultdict(int), defaultdict(int)
with open(path) as f:
    for r in csv.DictReader(f):
        pred = float(r["p_yes"]) > float(r["p_no"])
        ok[r["condition"]] += int(pred == (r["swap"] == "1"))
        n[r["condition"]] += 1
acc = {c: 100 * ok[c] / n[c] for c in n}

cols = [("ko", "within"), ("ko", "between"), ("patch", "within"), ("patch", "between"), ("patch", "both")]
ref = {"ko": "ft", "patch": "base"}
bands = [("early", "Early"), ("mid", "Middle"), ("late", "Late")]

print(f"n per condition: {n['base']}  ({n['base'] // 2} scenes)")
print(f"{'':8}" + "".join(f"{a + '_' + b:>15}" for a, b in cols))
print(f"{'None':8}" + "".join(f"{acc[ref[a]]:>15.1f}" for a, _ in cols))
for b, _ in bands:
    print(f"{b:8}" + "".join(f"{acc[f'{a}_{k}_{b}']:>15.1f}" for a, k in cols))

print()
print(f"    None   & " + " & ".join(f"{acc[ref[a]]:.1f}" for a, _ in cols) + r" \\")
print(r"    \addlinespace[3pt]")
for b, label in bands:
    print(f"    {label:6} & " + " & ".join(f"{acc[f'{a}_{k}_{b}']:.1f}" for a, k in cols) + r" \\")
