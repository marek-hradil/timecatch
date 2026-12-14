"""Plan the batch jobs for one config set: which configs, split into how many parts,
with which time limit. Used by cluster/generic/submit.sh; stdlib only (Python >= 3.6),
so it runs on a login node before .venv exists.

Each config's slurm.time (x --factor) is its estimated whole-run budget. A config whose
budget fits in --hours (minus 15 min for model + image loading) runs as one job; larger
ones are split into k parts (sharding.py) and every part gets the full --hours limit, so
no job is longer than --hours. Knockout/patching is planned at 30 s per scene.

Output, one job per line, tab-separated: config  shard(i/k or -)  HH:MM:SS  job-name
(knockout: config is "knockout").

  python3 scripts/plan_jobs.py ablation-full --hours 4 [--pending] [--smoke] [filter ...]
"""

import argparse
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sharding import shard_bounds  # noqa: E402  # pyright: ignore[reportMissingImports]

FULL_SIZE = {"clevrer": 4997, "craft": 858, "drive-lm": 696, "mtl-aqa": 338}
LOAD_OVERHEAD_H = 0.25
KNOCKOUT_S_PER_SCENE = 30      # measured 13.7 s on an 80 GB pod GPU; ~2x margin
KNOCKOUT_ROWS_PER_SCENE = 34   # 17 conditions x (in order, swapped)
STAMP = r"_\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d"


def field(text, key):
    m = re.search(r"^%s:\s*\"?([^\"#\n]*?)\"?\s*(?:#.*)?$" % re.escape(key), text, re.M)
    return m.group(1).strip() if m else None


def hours(hms):
    parts = [float(x) for x in hms.split(":")]
    while len(parts) < 3:
        parts.append(0.0)
    return parts[0] + parts[1] / 60 + parts[2] / 3600


def hms(h):
    s = int(round(h * 3600))
    return "%02d:%02d:%02d" % (s // 3600, (s % 3600) // 60, s % 60)


def rows(path):
    with open(str(path)) as f:
        return max(sum(1 for _ in f) - 1, 0)


def split(budget_h, target_h):
    """(k, per-job hours) for a whole-run budget."""
    usable = target_h - LOAD_OVERHEAD_H
    if budget_h + LOAD_OVERHEAD_H <= target_h:
        return 1, budget_h + LOAD_OVERHEAD_H
    return int(math.ceil(budget_h / usable)), target_h


def exp_name(cfg_text):
    script = Path(field(cfg_text, "script") or "").name
    parts = [script, field(cfg_text, "dataset"), field(cfg_text, "model"), field(cfg_text, "exp_suffix")]
    return "_".join(p for p in parts if p)


def run_done(out_dir, name, expected):
    """Newest run dir called <name>_<stamp> has `expected` rows (any run, if expected is None)."""
    runs = sorted(d for d in out_dir.glob(name + "_*")
                  if re.fullmatch(re.escape(name) + STAMP, d.name) and (d / "results.csv").is_file())
    return bool(runs) and (expected is None or rows(runs[-1] / "results.csv") == expected)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("filters", nargs="*")
    ap.add_argument("--hours", type=float, default=4.0, help="max hours per job")
    ap.add_argument("--factor", type=float, default=1.0, help="scales every time budget")
    ap.add_argument("--pending", action="store_true", help="skip configs/parts that already have a complete run")
    ap.add_argument("--smoke", action="store_true", help="MTL-AQA configs only, unsplit, 30 min")
    ap.add_argument("--n", type=int, default=999, help="knockout scenes")
    a = ap.parse_args()

    if a.set == "knockout":
        budget = a.n * KNOCKOUT_S_PER_SCENE / 3600 * a.factor
        k, t = split(budget, a.hours)
        out = Path("results/knockout-patching-full")
        for i in range(1, k + 1):
            if a.pending and k > 1:
                f = out / ("unified_knockout_patching_clevrer_part%dof%d.csv" % (i, k))
                lo, hi = shard_bounds(a.n, i, k)
                if f.is_file() and rows(f) == (hi - lo) * KNOCKOUT_ROWS_PER_SCENE:
                    continue
            print("knockout\t%s\t%s\tknockout-patching%s" % ("%d/%d" % (i, k) if k > 1 else "-", hms(t),
                                                             "-p%dof%d" % (i, k) if k > 1 else ""))
        return

    cfg_dir = Path("config/experiments", a.set)
    if not cfg_dir.is_dir():
        sys.exit("no %s/" % cfg_dir)
    out_dir = Path("outputs-" + a.set)
    for cfg in sorted(cfg_dir.glob("*.yaml")):
        name = cfg.stem
        if any(f not in name for f in a.filters) or (a.smoke and "mtl-aqa" not in name):
            continue
        text = cfg.read_text()
        if a.smoke:
            print("%s\t-\t00:30:00\t%s" % (cfg, name))
            continue
        t_cfg = field(text, "  time") or field(text, "time") or "04:00:00"
        k, t = split(hours(t_cfg) * a.factor, a.hours)
        ds = field(text, "dataset") or ""
        n = FULL_SIZE.get(ds) if a.set.endswith("-full") else None
        base = exp_name(text)
        if a.pending and run_done(out_dir, base, n):
            continue  # a complete unsharded run exists
        for i in range(1, k + 1):
            shard = "%d/%d" % (i, k) if k > 1 else "-"
            if a.pending and k > 1:
                expected = None
                if n:
                    lo, hi = shard_bounds(n, i, k)
                    expected = hi - lo
                if run_done(out_dir, "%s_part%dof%d" % (base, i, k), expected):
                    continue
            print("%s\t%s\t%s\t%s%s" % (cfg, shard, hms(t), name, "-p%dof%d" % (i, k) if k > 1 else ""))


if __name__ == "__main__":
    main()
