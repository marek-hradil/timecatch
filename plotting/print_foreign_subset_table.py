"""Frame-level anomaly with a foreign-frame replacement (Qwen3-VL-8B, subset).

results/foreign-subset/qwen3-vl-8b/corrupt_<task>_<dataset>.csv hold the first N
scenarios of the full-run order (config `limit`). The reference column is the
paper's Gaussian-noise corruption, results/qwen3-vl-8b/corrupt_<task>_<dataset>.csv,
restricted to the same N scenes. The noise run used different anomaly/position
draws, so the comparison is unpaired (same scenes, different corrupted frames).

Detect also reports the yes-rate and balanced accuracy (mean of the hit rate on
anomalous items and the correct-rejection rate on clean ones).

Usage:
  python plotting/print_foreign_subset_table.py [results-subdir]   (default: foreign-subset;
                                                                   e.g. foreign-named-subset)
"""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from print_main_table_detailed import DATASETS, _parse_corrupt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL = "qwen3-vl-8b"
SUBDIR = sys.argv[1] if len(sys.argv) > 1 else "foreign-subset"


def _rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _detect(rows: list[dict]) -> tuple[float, float, float, int]:
    scored = [(r["ground_truth"].strip() == "True", r["answer"].strip().lower() == "yes")
              for r in rows if r["answer"].strip().lower() in ("yes", "no")]
    n = len(scored)
    acc = 100 * sum(g == a for g, a in scored) / n
    yes = 100 * sum(a for _, a in scored) / n
    pos = [a for g, a in scored if g]
    neg = [not a for g, a in scored if not g]
    bal = 100 * (sum(pos) / len(pos) + sum(neg) / len(neg)) / 2
    return acc, bal, yes, n


def _localize(rows: list[dict]) -> tuple[float, float, int]:
    scored = []
    for r in rows:
        g, a = _parse_corrupt(r["ground_truth"]), _parse_corrupt(r["answer"])
        if g is not None and a is not None:
            scored.append((g[0] + 1 == a[0], 1 / int(r["seq_len"])))
    n = len(scored)
    return 100 * sum(c for c, _ in scored) / n, 100 * sum(ch for _, ch in scored) / n, n


def main() -> None:
    print(f"Frame Detect ({MODEL}, {SUBDIR})")
    print(f"{'Dataset':<10}{'n':>5}{'Foreign':>9}{'BalAcc':>8}{'Yes%':>7}{'Noise':>8}{'BalAcc':>8}{'Yes%':>7}")
    for ds in DATASETS:
        f = _rows(ROOT / "results" / SUBDIR / MODEL / f"corrupt_detect_{ds}.csv")
        z = _rows(ROOT / "results" / MODEL / f"corrupt_detect_{ds}.csv")[: len(f)]
        assert [r["scenario"] for r in f] == [r["scenario"] for r in z], ds
        fa, fb, fy, n = _detect(f)
        za, zb, zy, _ = _detect(z)
        print(f"{ds:<10}{n:>5}{fa:>9.1f}{fb:>8.1f}{fy:>7.0f}{za:>8.1f}{zb:>8.1f}{zy:>7.0f}")

    print(f"\nFrame Localize ({MODEL}, {SUBDIR})")
    print(f"{'Dataset':<10}{'n':>5}{'Foreign':>9}{'Noise':>8}{'Chance':>8}")
    for ds in DATASETS:
        f = _rows(ROOT / "results" / SUBDIR / MODEL / f"corrupt_localize_{ds}.csv")
        z = _rows(ROOT / "results" / MODEL / f"corrupt_localize_{ds}.csv")[: len(f)]
        assert [r["scenario"] for r in f] == [r["scenario"] for r in z], ds
        fa, chance, n = _localize(f)
        za, _, _ = _localize(z)
        print(f"{ds:<10}{n:>5}{fa:>9.1f}{za:>8.1f}{chance:>8.1f}")


if __name__ == "__main__":
    main()
