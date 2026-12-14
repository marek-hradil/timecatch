#!/bin/bash
# Step 4 (cluster login node). One SLURM job per experiment config of a set, so jobs
# run in parallel and a failed or timed-out config can be resubmitted on its own.
# Time limit per job: the config's slurm.time x G_TIME_FACTOR.
#
# Usage:
#   bash cluster/generic/submit.sh ablation-full [filter ...]   # every filter word must occur in the config name
#   bash cluster/generic/submit.sh ablation-full gemma-4-e4b thinking
#   bash cluster/generic/submit.sh video-full
#   bash cluster/generic/submit.sh foreign-named-full
#   bash cluster/generic/submit.sh knockout     # run_knockout_patching.sh, N=999 (N/OUT/DTYPE/CHECK_ONLY pass through)
# Env:
#   SMOKE=1    MTL-AQA configs only, 4 scenarios each, 30-min jobs, outputs to outputs-<set>-smoke/
#   PENDING=1  skip configs whose newest run in outputs-<set>/ already has every row
#   DRY=1      print the sbatch commands, submit nothing
# Submitted job ids are appended to logs/submitted-<set>.tsv; job logs: logs/<job-name>-<id>.out
set -euo pipefail
cd "$(dirname "$0")/../.."
source cluster/generic/env.sh
SET="${1:?usage: submit.sh <set> [filter ...]}"; shift
FILTERS=("$@")
mkdir -p logs

scale() {  # HH:MM:SS x G_TIME_FACTOR
  awk -v t="$1" -v f="${G_TIME_FACTOR:-1}" 'BEGIN { split(t, a, ":"); s = (a[1]*3600 + a[2]*60 + a[3]) * f;
    printf "%02d:%02d:%02d", int(s/3600), int((s%3600)/60), int(s%60) }'
}

flags=(--parsable --export=ALL --nodes=1 --ntasks=1 --cpus-per-task="${G_CPUS:-16}")
read -ra gpu <<< "${G_GPU_FLAG:---gres=gpu:1}"; flags+=("${gpu[@]}")
[ -n "${G_ACCOUNT:-}" ] && flags+=(--account="$G_ACCOUNT")
[ -n "${G_PARTITION:-}" ] && flags+=(--partition="$G_PARTITION")
[ -n "${G_QOS:-}" ] && flags+=(--qos="$G_QOS")
[ -n "${G_MEM:-}" ] && flags+=(--mem="$G_MEM")
read -ra extra <<< "${G_SBATCH_EXTRA:-}"; flags+=(${extra[@]+"${extra[@]}"})

submit() {  # submit <job-name> <time> <label>; job env comes from the caller's exports
  local name=$1 time=$2 label=$3 id
  if [ -n "${DRY:-}" ]; then
    echo "DRY: EXP=${EXP:-} SCRIPT=${SCRIPT:-} RUNNER=${RUNNER:-} sbatch ${flags[*]} --time=$time --job-name=$name --output=logs/%x-%j.out --error=logs/%x-%j.err cluster/generic/job.sbatch"
    return
  fi
  id=$(sbatch "${flags[@]}" --time="$time" --job-name="$name" \
         --output="logs/%x-%j.out" --error="logs/%x-%j.err" cluster/generic/job.sbatch)
  printf "%s\t%s\t%s\n" "$id" "$name" "$label" >> "logs/submitted-$SET.tsv"
  echo "  $id  $name  ($time)"
}

if [ "$SET" = knockout ]; then
  export RUNNER=run_knockout_patching.sh EXP= SCRIPT=
  submit knockout-patching "$(scale 12:00:00)" "run_knockout_patching.sh N=${N:-999}"
  exit 0
fi

[ -d "config/experiments/$SET" ] || { echo "no config/experiments/$SET/" >&2; exit 1; }
cfgs=("config/experiments/$SET"/*.yaml)

# keep configs whose name contains every filter word (and only MTL-AQA for SMOKE)
sel=()
for c in "${cfgs[@]}"; do
  n=$(basename "$c" .yaml); ok=1
  for f in ${FILTERS[@]+"${FILTERS[@]}"}; do [[ "$n" == *"$f"* ]] || ok=0; done
  [ -n "${SMOKE:-}" ] && [[ "$n" != *mtl-aqa* ]] && ok=0
  [ $ok = 1 ] && sel+=("$c")
done

if [ -n "${PENDING:-}" ] && [ ${#sel[@]} -gt 0 ]; then
  # A config is done when its newest output dir has a results.csv with every row.
  pending=$(.venv/bin/python - "$SET" "${sel[@]}" <<'PY'
import re, sys, yaml
from pathlib import Path
set_, cfgs = sys.argv[1], sys.argv[2:]
FULL = {"clevrer": 4997, "craft": 858, "drive-lm": 696, "mtl-aqa": 338}
out = Path(f"outputs-{set_}")
for c in cfgs:
    cfg = yaml.safe_load(Path(c).read_text())
    name = "_".join(x for x in (Path(cfg["script"]).name, cfg["dataset"], cfg["model"], cfg.get("exp_suffix")) if x)
    runs = sorted(d for d in out.glob(f"{name}_*") if re.fullmatch(re.escape(name) + r"_\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d", d.name)
                  and (d / "results.csv").is_file())
    done = runs and sum(1 for _ in open(runs[-1] / "results.csv")) - 1 == FULL[cfg["dataset"]]
    if not done:
        print(c)
PY
)
  sel=()
  while IFS= read -r c; do [ -n "$c" ] && sel+=("$c"); done <<< "$pending"
fi

echo "=== $SET: ${#sel[@]} job(s)${SMOKE:+ (smoke)}${PENDING:+ (pending only)}"
for c in ${sel[@]+"${sel[@]}"}; do
  n=$(basename "$c" .yaml)
  script=$(sed -n 's/^script:[[:space:]]*//p' "$c")
  time=$(sed -n 's/^[[:space:]]*time:[[:space:]]*"\{0,1\}\([0-9:]*\)"\{0,1\}.*/\1/p' "$c" | head -1)
  [ -n "$time" ] || time=04:00:00
  time=$(scale "$time")
  if [ -n "${SMOKE:-}" ]; then
    mkdir -p logs/smoke-configs
    smoke="logs/smoke-configs/$n.yaml"
    { sed -e '/^limit: /d' -e "s/^out_dir: .*/out_dir: outputs-$SET-smoke/" "$c"; echo "limit: 4"; } > "$smoke"
    c=$smoke; time=00:30:00
  fi
  export EXP="$c" SCRIPT="$script" RUNNER=
  submit "$n" "$time" "$c"
done
echo "status: squeue -u \$USER   |   when done: bash cluster/generic/collect.sh $SET${SMOKE:+-smoke}"
