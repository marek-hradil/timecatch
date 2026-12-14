"""Copy the newest results.csv of every experiment in outputs-<set>/ into results/<set>/.

Output directories are named <task>_<dataset>_<model>[_<suffix>]_<YYYY-MM-DD>_<HH-MM-SS>
(Results in results.py). For each (task, dataset, model, suffix) the newest directory
that has a results.csv wins. Layouts, as the plotting scripts expect them:

  ablation-*  flat:      results/<set>/<task>_<dataset>_<model>_<suffix>.csv
                         (+ thinking_<dataset>_<model>_<suffix>.csv when thinking.csv exists)
  any other   per model: results/<set>/<model>/<task>_<dataset>.csv

For *-full sets the row count is checked against the dataset size; a shorter CSV
(interrupted run) is reported as INCOMPLETE and still copied, so it is visible.

Usage:
  python scripts/collect_outputs.py ablation-full
  python scripts/collect_outputs.py video-full --src outputs-video-full-smoke --dest results/video-full-smoke
"""

import argparse
import re
import shutil
import sys
from pathlib import Path

NAME = re.compile(
    r"^(?P<task>swap_detect|swap_localize|corrupt_detect|corrupt_localize)"
    r"_(?P<ds>[^_]+)_(?P<model>[^_]+)(?:_(?P<suffix>[^_]+))?"
    r"_(?P<stamp>\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})$"
)
FULL_SIZE = {"clevrer": 4997, "craft": 858, "drive-lm": 696, "mtl-aqa": 338}


def rows(path: Path) -> int:
    with open(path) as f:
        return max(sum(1 for _ in f) - 1, 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("set", help="config set name, e.g. ablation-full, video-full, foreign-named-full")
    ap.add_argument("--src", help="default: outputs-<set>")
    ap.add_argument("--dest", help="default: results/<set>")
    args = ap.parse_args()
    src = Path(args.src or f"outputs-{args.set}")
    dest = Path(args.dest or f"results/{args.set}")
    flat = args.set.startswith("ablation")
    if not src.is_dir():
        sys.exit(f"no {src}/")

    newest: dict[tuple, tuple[str, Path]] = {}
    for d in src.iterdir():
        m = NAME.match(d.name)
        if not m or not (d / "results.csv").is_file():
            continue
        key = (m["task"], m["ds"], m["model"], m["suffix"])
        if key not in newest or m["stamp"] > newest[key][0]:
            newest[key] = (m["stamp"], d)

    incomplete = 0
    for (task, ds, model, suffix), (_, d) in sorted(newest.items(), key=lambda kv: tuple(x or "" for x in kv[0])):
        stem = "_".join(x for x in (ds, model, suffix) if x)
        if flat:
            target = dest / f"{task}_{stem}.csv"
        else:
            target = dest / model / f"{task}_{ds}.csv"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(d / "results.csv", target)
        n = rows(target)
        note = ""
        if args.set.endswith("-full") and ds in FULL_SIZE and n != FULL_SIZE[ds]:
            note = f"  INCOMPLETE ({n}/{FULL_SIZE[ds]})"
            incomplete += 1
        print(f"  {target} ({n} rows) <- {d}{note}")
        if flat and (d / "thinking.csv").is_file():
            shutil.copy2(d / "thinking.csv", dest / f"thinking_{stem}.csv")
    print(f"{len(newest)} experiments collected into {dest}/" + (f", {incomplete} incomplete" if incomplete else ""))


if __name__ == "__main__":
    main()
