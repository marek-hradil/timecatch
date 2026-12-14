"""Video mode vs image mode on the video-subset evaluation (temporal tasks).

results/video-subset/<video-model>/<task>_<dataset>.csv hold the first N
scenarios of the full-run order (config `limit`), so their rows match rows
1..N of results/<image-model>/<task>_<dataset>.csv scene-for-scene. This script
checks that alignment, then reports per (model, task, dataset):
  image-mode accuracy on the same N rows, video-mode accuracy, the delta, and an
  exact McNemar p-value (paired: same items, two conditions).

Scoring matches print_main_table_detailed.py (answers that fail to parse are
dropped from both conditions for that item).

Usage:
  python plotting/print_video_subset_table.py
"""

import csv
import sys
from pathlib import Path

from statsmodels.stats.contingency_tables import mcnemar

sys.path.insert(0, str(Path(__file__).parent))

from print_main_table_detailed import DATASETS, _parse_swap  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TASKS = {"swap_detect": "Temporal Detect", "swap_localize": "Temporal Localize"}
# video-mode model -> (image-mode model, display name)
PAIRS = {
    "qwen3-vl-8b-video-dup":   ("qwen3-vl-8b",   "Qwen3-VL-8B"),
    "qwen2-5-vl-7b-video-dup": ("qwen2-5-vl-7b", "Qwen2.5-VL-7B"),
    "intern-vl-3-video":       ("intern-vl-3",   "InternVL3-8B"),
    "intern-vl-3-5-video":     ("intern-vl-3-5", "InternVL3.5-8B"),
    "gemma-4-e4b-video":       ("gemma-4-e4b",   "Gemma-4-E4B"),
}


def _correct(task: str, gt: str, ans: str) -> bool | None:
    if task == "swap_detect":
        a = ans.strip().lower()
        if a not in ("yes", "no"):
            return None
        return (gt.strip() == "True") == (a == "yes")
    g, a = _parse_swap(gt), _parse_swap(ans)
    if g is None or a is None:
        return None
    shifted = (g[0] + 1, g[1] + 1)
    return a == shifted or a == (shifted[1], shifted[0])


def _rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    header = f"{'Model':<16}{'Task':<19}{'Dataset':<10}{'n':>5}{'Image':>8}{'Video':>8}{'Δ':>7}{'p':>9}"
    print(header)
    print("-" * len(header))
    for vid, (img, name) in PAIRS.items():
        for task, label in TASKS.items():
            for ds in DATASETS:
                vpath = ROOT / "results" / "video-subset" / vid / f"{task}_{ds}.csv"
                ipath = ROOT / "results" / img / f"{task}_{ds}.csv"
                if not vpath.exists() or not ipath.exists():
                    print(f"{name:<16}{label:<19}{ds:<10}  missing {vpath.name if not vpath.exists() else ipath}")
                    continue
                vrows = _rows(vpath)
                irows = _rows(ipath)[: len(vrows)]
                for v, i in zip(vrows, irows):
                    if (v["scenario"], v["ground_truth"]) != (i["scenario"], i["ground_truth"]):
                        raise SystemExit(f"row mismatch in {vpath}: {v['scenario']} vs {i['scenario']}")
                pairs = [
                    (ci, cv)
                    for v, i in zip(vrows, irows)
                    if (ci := _correct(task, i["ground_truth"], i["answer"])) is not None
                    and (cv := _correct(task, v["ground_truth"], v["answer"])) is not None
                ]
                n = len(pairs)
                acc_i = 100 * sum(ci for ci, _ in pairs) / n
                acc_v = 100 * sum(cv for _, cv in pairs) / n
                b = sum(ci and not cv for ci, cv in pairs)
                c = sum(cv and not ci for ci, cv in pairs)
                p = mcnemar([[0, b], [c, 0]], exact=True).pvalue if b + c else 1.0
                print(f"{name:<16}{label:<19}{ds:<10}{n:>5}{acc_i:>8.1f}{acc_v:>8.1f}{acc_v - acc_i:>+7.1f}{p:>9.3f}")
        print()


if __name__ == "__main__":
    main()
