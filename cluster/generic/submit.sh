#!/bin/bash
# Step 4 (cluster login node). Submit the batch jobs of one config set, SLURM (sbatch) or
# LSF (bsub) per G_SCHEDULER. No job runs longer than G_JOB_HOURS (default 4): configs
# whose time budget (slurm.time x G_TIME_FACTOR) is larger are split into k parts that run
# as separate jobs (scripts/plan_jobs.py, sharding.py); collect.sh merges them again.
#
# Usage:
#   bash cluster/generic/submit.sh ablation-full [filter ...]   # every filter word must occur in the config name
#   bash cluster/generic/submit.sh ablation-full gemma-4-e4b thinking
#   bash cluster/generic/submit.sh video-full
#   bash cluster/generic/submit.sh foreign-named-full
#   bash cluster/generic/submit.sh knockout     # run_knockout_patching.sh over N=999 scenes, in parts
# Env:
#   SMOKE=1    MTL-AQA configs only, unsplit, 4 scenarios each, 30-min jobs, outputs to outputs-<set>-smoke/
#   PENDING=1  skip configs/parts that already have a complete run (resubmit after failures/timeouts)
#   DRY=1      print what would be submitted, submit nothing
# Job ids go to logs/submitted-<set>.tsv; job logs: logs/<job-name>-<id>.out/.err
# (LSF: the generated job scripts are kept in logs/jobscripts/).
set -euo pipefail
cd "$(dirname "$0")/../.."
source cluster/generic/env.sh
SET="${1:?usage: submit.sh <set> [filter ...]}"; shift
SCHED="${G_SCHEDULER:-slurm}"
mkdir -p logs

cap() {  # cap HH:MM:SS at G_MAX_WALLTIME
  [ -z "${G_MAX_WALLTIME:-}" ] && { echo "$1"; return; }
  awk -v t="$1" -v c="$G_MAX_WALLTIME" 'function s(x, a, n) { n = split(x, a, ":"); return a[1]*3600 + a[2]*60 + (n > 2 ? a[3] : 0) }
    BEGIN { print (s(t) > s(c) ? c : t) }'
}

slurm_flags=(--parsable --export=ALL --nodes=1 --ntasks=1 --cpus-per-task="${G_CPUS:-16}")
read -ra gpu <<< "${G_GPU_FLAG:---gres=gpu:1}"; slurm_flags+=("${gpu[@]}")
[ -n "${G_ACCOUNT:-}" ] && slurm_flags+=(--account="$G_ACCOUNT")
[ -n "${G_PARTITION:-}" ] && slurm_flags+=(--partition="$G_PARTITION")
[ -n "${G_QOS:-}" ] && slurm_flags+=(--qos="$G_QOS")
[ -n "${G_MEM:-}" ] && slurm_flags+=(--mem="$G_MEM")
read -ra extra <<< "${G_SBATCH_EXTRA:-}"
IFS=';' read -ra lsf_extra <<< "${G_LSF_EXTRA:-}"   # LSF: ';'-separated #BSUB directives

lsf_script() {  # lsf_script <job-name> <HH:MM:SS> -> path of a generated bsub script
  local name=$1 time=$2 f x v
  mkdir -p logs/jobscripts
  f="logs/jobscripts/$name.lsf"
  {
    echo "#!/bin/bash"
    [ -n "${G_PARTITION:-}" ] && echo "#BSUB -q $G_PARTITION"
    echo "#BSUB -J $name"
    echo "#BSUB -n ${G_CPUS:-8}"
    echo '#BSUB -R "span[hosts=1]"'
    if [ -n "${G_MEM:-}" ]; then   # DTU LSF: per core
      echo "#BSUB -R \"rusage[mem=$G_MEM]\""
      echo "#BSUB -M $G_MEM"
    fi
    echo "#BSUB -gpu \"${G_GPU_FLAG:-num=1:mode=exclusive_process}\""
    echo "#BSUB -W ${time%:*}"     # LSF walltime is HH:MM
    echo "#BSUB -oo logs/$name-%J.out"
    echo "#BSUB -eo logs/$name-%J.err"
    for x in ${lsf_extra[@]+"${lsf_extra[@]}"}; do x="${x#"${x%%[![:space:]]*}"}"; [ -n "$x" ] && echo "#BSUB $x"; done
    echo "export G_REMOTE_DIR='$G_REMOTE_DIR' EXP='${EXP:-}' SCRIPT='${SCRIPT:-}' RUNNER='${RUNNER:-}' SHARD='${SHARD:-}'"
    for v in N OUT DTYPE CHECK_ONLY OVERWRITE ADAPTER; do
      [ -n "${!v:-}" ] && echo "export $v='${!v}'"
    done
    echo "cd '$G_REMOTE_DIR' && exec bash cluster/generic/job.sh"
  } > "$f"
  echo "$f"
}

submit() {  # submit <job-name> <HH:MM:SS> <label>; job env from exports EXP/SCRIPT/RUNNER/SHARD
  local name=$1 time=$2 label=$3 id out f
  if [ "$SCHED" = lsf ]; then
    f=$(lsf_script "$name" "$time")
    if [ -n "${DRY:-}" ]; then echo "DRY: bsub < $f  ($time${SHARD:+, part $SHARD})"; return; fi
    out=$(bsub < "$f")
    id=$(sed -n 's/^Job <\([0-9]*\)>.*/\1/p' <<< "$out")
    [ -n "$id" ] || { echo "bsub failed for $name: $out" >&2; return 1; }
  else
    if [ -n "${DRY:-}" ]; then
      echo "DRY: EXP=${EXP:-} SCRIPT=${SCRIPT:-} RUNNER=${RUNNER:-} SHARD=${SHARD:-} sbatch ${slurm_flags[*]} ${extra[*]:-} --time=$time --job-name=$name cluster/generic/job.sh"
      return
    fi
    id=$(sbatch "${slurm_flags[@]}" ${extra[@]+"${extra[@]}"} --time="$time" --job-name="$name" \
           --output="logs/%x-%j.out" --error="logs/%x-%j.err" cluster/generic/job.sh)
  fi
  printf "%s\t%s\t%s\n" "$id" "$name" "$label" >> "logs/submitted-$SET.tsv"
  echo "  $id  $name  ($time)"
}

plan_args=(--hours "${G_JOB_HOURS:-4}" --factor "${G_TIME_FACTOR:-1}")
[ -n "${PENDING:-}" ] && plan_args+=(--pending)
[ -n "${SMOKE:-}" ] && plan_args+=(--smoke)
[ "$SET" = knockout ] && plan_args+=(--n "${N:-999}")
plan=$(.venv/bin/python scripts/plan_jobs.py "$SET" "${plan_args[@]}" "$@")
njobs=$(printf "%s" "$plan" | grep -c . || true)
echo "=== $SET: $njobs job(s) via $SCHED, max ${G_JOB_HOURS:-4} h each${SMOKE:+ (smoke)}${PENDING:+ (pending only)}"

while IFS=$'\t' read -r cfg shard time name; do
  [ -n "$cfg" ] || continue
  time=$(cap "$time")
  export SHARD=""; [ "$shard" != "-" ] && SHARD="$shard"
  if [ "$cfg" = knockout ]; then
    export RUNNER=run_knockout_patching.sh EXP= SCRIPT=
    submit "$name" "$time" "knockout N=${N:-999} ${SHARD:-unsplit}"
    continue
  fi
  script=$(sed -n 's/^script:[[:space:]]*//p' "$cfg")
  if [ -n "${SMOKE:-}" ]; then
    mkdir -p logs/smoke-configs
    smoke="logs/smoke-configs/$name.yaml"
    { sed -e '/^limit: /d' -e "s/^out_dir: .*/out_dir: outputs-$SET-smoke/" "$cfg"; echo "limit: 4"; } > "$smoke"
    cfg=$smoke
  fi
  export EXP="$cfg" SCRIPT="$script" RUNNER=
  submit "$name" "$time" "$cfg ${SHARD:-unsplit}"
done <<< "$plan"

if [ "$SCHED" = lsf ]; then status=bjobs; else status="squeue -u \$USER"; fi
echo "status: $status   |   when done: bash cluster/generic/collect.sh ${SET}${SMOKE:+-smoke}"
