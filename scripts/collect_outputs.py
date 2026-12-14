"""Copy the newest run of every experiment in outputs-<set>/ into results/<set>/,
merging sharded runs (see sharding.py) back into one CSV.

Output directories are named
    <task>_<dataset>_<model>[_<suffix>][_part<i>of<k>]_<YYYY-MM-DD>_<HH-MM-SS>
For each (task, dataset, model, suffix) the candidates are the newest unsharded run and,
per k, the newest run of each part 1..k concatenated in part order. The newest complete
candidate wins; with none complete, the one with most rows is copied and flagged.
Complete = every part present and, for *-full sets, every row present.

Layouts, as the plotting scripts expect them:
  ablation-*  flat:      results/<set>/<task>_<dataset>_<model>_<suffix>.csv
                         (+ thinking_<dataset>_<model>_<suffix>.csv from thinking.csv)
  any other   per model: results/<set>/<model>/<task>_<dataset>.csv
  knockout    concatenates results/knockout-patching-full/unified_knockout_patching_clevrer_part<i>of<k>.csv
              into unified_knockout_patching_clevrer.csv (all parts required)

Usage:
  python scripts/collect_outputs.py ablation-full
  python scripts/collect_outputs.py video-full --src outputs-video-full-smoke --dest results/video-full-smoke
  python scripts/collect_outputs.py knockout
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sharding import shard_bounds  # noqa: E402  # pyright: ignore[reportMissingImports]

NAME = re.compile(
    r"^(?P<task>swap_detect|swap_localize|corrupt_detect|corrupt_localize)"
    r"_(?P<ds>[^_]+)_(?P<model>[^_]+)(?:_(?P<suffix>(?!part\d)[^_]+))?"
    r"(?:_part(?P<i>\d+)of(?P<k>\d+))?"
    r"_(?P<stamp>\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})$"
)
FULL_SIZE = {"clevrer": 4997, "craft": 858, "drive-lm": 696, "mtl-aqa": 338}


def read_rows(path: Path) -> tuple[str, list[str]]:
    lines = path.read_text().splitlines(keepends=True)
    return (lines[0], lines[1:]) if lines else ("", [])


def candidates(runs: dict, expected: int | None) -> list[dict]:
    """runs: {None: [(stamp, dir)], k: {i: [(stamp, dir)]}} -> candidate dicts."""
    out = []
    if runs.get(None):
        stamp, d = max(runs[None])
        header, rows = read_rows(d / "results.csv")
        out.append(dict(stamp=stamp, dirs=[d], header=header, rows=rows, missing=[],
                        complete=expected is None or len(rows) == expected, label=d.name))
    for k, parts in runs.items():
        if k is None:
            continue
        header, rows, dirs, missing, short, stamp = "", [], [], [], [], ""
        for i in range(1, k + 1):
            if i not in parts:
                missing.append(i)
                continue
            s, d = max(parts[i])
            h, r = read_rows(d / "results.csv")
            header = header or h
            if expected is not None:
                lo, hi = shard_bounds(expected, i, k)
                if len(r) != hi - lo:
                    short.append(i)
            rows += r; dirs.append(d); stamp = max(stamp, s)
        complete = not missing and not short and (expected is None or len(rows) == expected)
        label = f"{k} parts" + (f", missing {missing}" if missing else "") + (f", short {short}" if short else "")
        out.append(dict(stamp=stamp, dirs=dirs, header=header, rows=rows, missing=missing,
                        complete=complete, label=label))
    return out


def collect(set_name: str, src: Path, dest: Path) -> None:
    flat = set_name.startswith("ablation")
    if not src.is_dir():
        sys.exit(f"no {src}/")
    groups: dict[tuple, dict] = {}
    for d in src.iterdir():
        m = NAME.match(d.name)
        if not m or not (d / "results.csv").is_file():
            continue
        key = (m["task"], m["ds"], m["model"], m["suffix"])
        runs = groups.setdefault(key, {})
        if m["k"] is None:
            runs.setdefault(None, []).append((m["stamp"], d))
        else:
            runs.setdefault(int(m["k"]), {}).setdefault(int(m["i"]), []).append((m["stamp"], d))

    flagged = 0
    for key in sorted(groups, key=lambda t: tuple(x or "" for x in t)):
        task, ds, model, suffix = key
        expected = FULL_SIZE.get(ds) if set_name.endswith("-full") else None
        cands = candidates(groups[key], expected)
        done = [c for c in cands if c["complete"]]
        best = max(done, key=lambda c: c["stamp"]) if done else max(cands, key=lambda c: len(c["rows"]))
        stem = "_".join(x for x in (ds, model, suffix) if x)
        target = dest / f"{task}_{stem}.csv" if flat else dest / model / f"{task}_{ds}.csv"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(best["header"] + "".join(best["rows"]))
        note = ""
        if not best["complete"]:
            flagged += 1
            note = f"  INCOMPLETE ({len(best['rows'])}" + (f"/{expected}" if expected else "") + " rows)"
        print(f"  {target} ({len(best['rows'])} rows) <- {best['label']}{note}")
        if flat:
            thinking = [d / "thinking.csv" for d in best["dirs"] if (d / "thinking.csv").is_file()]
            if thinking:
                header, rows = read_rows(thinking[0])
                for t in thinking[1:]:
                    rows += read_rows(t)[1]
                (dest / f"thinking_{stem}.csv").write_text(header + "".join(rows))
    print(f"{len(groups)} experiments collected into {dest}/" + (f", {flagged} incomplete" if flagged else ""))


def collect_knockout(directory: Path) -> None:
    pat = re.compile(r"^unified_knockout_patching_clevrer_part(\d+)of(\d+)\.csv$")
    parts: dict[int, dict[int, Path]] = {}
    for f in directory.glob("*_part*of*.csv"):
        m = pat.match(f.name)
        if m:
            parts.setdefault(int(m[2]), {})[int(m[1])] = f
    if not parts:
        print(f"  no knockout parts in {directory}/")
        return
    k = max(parts, key=lambda k: len(parts[k]))
    missing = [i for i in range(1, k + 1) if i not in parts[k]]
    if missing:
        print(f"  knockout: {k} parts, missing {missing}; not merged")
        return
    header, rows = "", []
    for i in range(1, k + 1):
        h, r = read_rows(parts[k][i])
        header = header or h
        rows += r
    target = directory / "unified_knockout_patching_clevrer.csv"
    target.write_text(header + "".join(rows))
    print(f"  {target} ({len(rows)} rows, {len(rows) // 34} scenes) <- {k} parts")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("set", help="config set name (ablation-full, video-full, foreign-named-full, ...) or 'knockout'")
    ap.add_argument("--src", help="default: outputs-<set> (knockout: results/knockout-patching-full)")
    ap.add_argument("--dest", help="default: results/<set>")
    args = ap.parse_args()
    if args.set == "knockout":
        collect_knockout(Path(args.src or "results/knockout-patching-full"))
        return
    collect(args.set, Path(args.src or f"outputs-{args.set}"), Path(args.dest or f"results/{args.set}"))


if __name__ == "__main__":
    main()
