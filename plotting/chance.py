"""Random-chance baselines for the detect / localize tasks.

Detect tasks are binary (50%). Localize chance depends on sequence length:
  corrupt_localize: guess 1 frame out of n           -> 1/n
  swap_localize:    guess 1 adjacent pair out of n-1 -> 1/(n-1)
Chance over a set of scenarios is the mean of the per-scenario chance.
"""

import csv
from pathlib import Path

DETECT_TASKS = ("corrupt_detect", "swap_detect")


def seq_chance(task: str, n: int) -> float:
    """Random-chance accuracy (%) for a single scenario with n frames."""
    if task in DETECT_TASKS:
        return 50.0
    if task == "corrupt_localize":
        return 100.0 / n
    if task == "swap_localize":
        return 100.0 / (n - 1)
    raise ValueError(f"Unknown task {task!r}")


def chance_from_lengths(task: str, lengths: list[int]) -> float:
    """Random-chance accuracy (%) averaged over scenarios with the given seq_lens."""
    if task in DETECT_TASKS:
        return 50.0
    if not lengths:
        return 0.0
    return sum(seq_chance(task, n) for n in lengths) / len(lengths)


def reference_lengths(root: Path, task: str, ds: str) -> list[int]:
    """seq_len of every scenario for (task, ds), read from the first results dir."""
    # All models are evaluated on the same scenarios, so any results dir will do
    ref_dir = next(
        (d for d in sorted((root / "results").iterdir()) if d.is_dir()),
        None,
    )
    lengths: list[int] = []
    if ref_dir is not None:
        path = ref_dir / f"{task}_{ds}.csv"
        if path.exists():
            with open(path, newline="") as f:
                for r in csv.DictReader(f):
                    try:
                        lengths.append(int(r["seq_len"]))
                    except (KeyError, ValueError):
                        pass
    return lengths


def compute_chance(root: Path, tasks: list[str], datasets: list[str]) -> dict[tuple[str, str], float]:
    """Per-(task, dataset) chance from the actual seq_len distributions."""
    return {
        (task, ds): chance_from_lengths(task, reference_lengths(root, task, ds))
        for task in tasks
        for ds in datasets
    }


def compute_pooled_chance(root: Path, tasks: list[str], datasets: list[str]) -> dict[str, float]:
    """Per-task chance pooled over all datasets' scenarios (matches sample-weighted accuracy)."""
    return {
        task: chance_from_lengths(task, [n for ds in datasets for n in reference_lengths(root, task, ds)])
        for task in tasks
    }
