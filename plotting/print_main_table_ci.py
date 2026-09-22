import csv
import sys
from pathlib import Path

from statsmodels.stats.proportion import proportion_confint

sys.path.insert(0, str(Path(__file__).parent))

from print_main_table_detailed import (  # noqa: E402
    DATASETS,
    INCLUDE,
    MODEL_NAMES,
    MODEL_ORDER,
    TASKS,
    TASK_LABELS,
    _parse_corrupt,
    _parse_swap,
)
from chance import compute_chance  # noqa: E402

CONF = 0.95

DS_FULL = {
    "clevrer": "CLEVRER",
    "craft": "CRAFT",
    "drive-lm": "DriveLM",
    "mtl-aqa": "MTL-AQA",
}

# ---------------------------------------------------------------------------
# Counts (same scoring as print_main_table_detailed, but returning n)
# ---------------------------------------------------------------------------


def _counts_detect(path: Path) -> tuple[int, int]:
    correct = total = 0
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            ans = r["answer"].strip().lower()
            if ans not in ("yes", "no"):
                continue
            gt = r["ground_truth"].strip() == "True"
            correct += int(gt == (ans == "yes"))
            total += 1
    return correct, total


def _counts_localize(path: Path, task: str) -> tuple[int, int]:
    parse = _parse_swap if task == "swap_localize" else _parse_corrupt
    correct = total = 0
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            gt = parse(r["ground_truth"])
            ans = parse(r["answer"])
            if gt is None or ans is None:
                continue
            shifted = tuple(g + 1 for g in gt)
            if task == "swap_localize":
                exact = ans == shifted or ans == (shifted[1], shifted[0])
            else:
                exact = ans == shifted
            correct += int(exact)
            total += 1
    return correct, total


def task_counts(path: Path, task: str) -> tuple[int, int]:
    if task in ("corrupt_detect", "swap_detect"):
        return _counts_detect(path)
    return _counts_localize(path, task)


def wilson(correct: int, total: int) -> tuple[float, float, float]:
    """Return (point, lo, hi) as percentages, using the Wilson score interval."""
    if total == 0:
        return float("nan"), float("nan"), float("nan")
    lo, hi = proportion_confint(correct, total, alpha=1 - CONF, method="wilson")
    return 100 * correct / total, 100 * lo, 100 * hi


def collect(root: Path):
    """-> {model: {(task, ds): (point, lo, hi, correct, total)}}"""
    out = {}
    for model in MODEL_ORDER:
        if model not in INCLUDE:
            continue
        cells = {}
        for task in TASKS:
            for ds in DATASETS:
                path = root / "results" / model / f"{task}_{ds}.csv"
                if not path.exists():
                    cells[(task, ds)] = None
                    continue
                c, n = task_counts(path, task)
                cells[(task, ds)] = (*wilson(c, n), c, n)
        out[model] = cells
    return out


def fmt_cell(cell, bold: bool) -> str:
    if cell is None:
        return "--"
    pt, lo, hi, _, _ = cell
    point = f"{pt:.1f}"
    if bold:
        point = rf"\textbf{{{point}}}"
    return rf"{point}\,\ci{{[{lo:.1f},\,{hi:.1f}]}}"


def best_per_cell(data):
    """(task, ds) -> model with the highest point estimate."""
    best = {}
    for task in TASKS:
        for ds in DATASETS:
            vals = [(d[(task, ds)][0], m) for m, d in data.items() if d[(task, ds)]]
            if vals:
                best[(task, ds)] = max(vals)[1]
    return best


def print_table(data, chance) -> None:
    """(task x dataset) as rows, models as columns.

    Only 2 + len(models) columns wide instead of 17, so the exact [lo, hi]
    bounds fit at full size in a single table.
    """
    best = best_per_cell(data)
    models = [m for m in MODEL_ORDER if m in data]
    ncols = 2 + len(models)

    print(r"% Preamble: booktabs + xcolor (both already loaded in acl_latex.tex).")
    # 7pt grey against 10pt black: readable, clearly subordinate.
    print(r"\newcommand{\ci}[1]{{\fontsize{7}{8}\selectfont\color{black!55}#1}}")
    print(r"\begin{table*}[t!]")
    print(r"    \centering")
    print(r"    \setlength{\tabcolsep}{1.5pt}")
    print(r"    \small")
    print(
        r"    \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lc"
        + "c" * len(models)
        + "@{}}"
    )
    print(r"    \toprule")
    print("     & Random & " + " & ".join(MODEL_NAMES[m] for m in models) + r" \\")
    for task in TASKS:
        # Group heading is a banded row: full-width \midrule above and below, so
        # it reads as an ordinary row rather than a floating sub-caption.
        print(r"    \midrule")
        print(
            rf"    \multicolumn{{{ncols}}}{{@{{}}l}}"
            rf"{{\textit{{{TASK_LABELS[task]}}}}} \\"
        )
        print(r"    \midrule")
        for ds in DATASETS:
            cells = " & ".join(
                fmt_cell(data[m][(task, ds)], best.get((task, ds)) == m) for m in models
            )
            print(rf"    \quad {DS_FULL[ds]} & {chance[(task, ds)]:.1f} & {cells} \\")
    print(r"    \bottomrule")
    print(r"    \end{tabular*}")

    pct = int(round(CONF * 100))
    print(rf"""    \caption{{Detection and localization accuracy (\%) across datasets
    (the same runs as Table~\ref{{tab:detailed_results}}), with {pct}\% Wilson score
    intervals, shown as [lower, upper] bounds. Each cell is a proportion over
    independent sequences, one trial per sequence: $n$ = 4{{,}}997 / 858 / 696 / 338
    for CLEVRER / CRAFT / DriveLM / MTL-AQA. Intervals are marginal and not
    corrected for multiple comparisons; bold marks the highest point estimate
    per row, which is not itself a significance claim.}}""")
    print(r"    \label{tab:detailed_results_ci}")
    print(r"\end{table*}")


def main() -> None:
    root = Path(".").resolve()
    data = collect(root)
    chance = compute_chance(root, TASKS, DATASETS)
    print_table(data, chance)


if __name__ == "__main__":
    main()
