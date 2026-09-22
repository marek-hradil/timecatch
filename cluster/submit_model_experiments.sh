#!/bin/bash
# Submit ONE job that runs a list of same-model configs with the model loaded once
# (scripts/run_model_experiments.py). The list file carries its own SLURM sizing in
# "# slurm-time: HH:MM:SS" and "# slurm-gpus: N" header lines.
# Run on the cluster login node; assumes the venv is prepared (cluster/prepare.sh).
#
# Usage: bash cluster/submit_model_experiments.sh <configs.txt> [out_root]
set -euo pipefail
cd "$(dirname "$0")/.."
source cluster/env.sh

if [ $# -lt 1 ]; then
  echo "Usage: $0 <configs.txt> [out_root]" >&2
  exit 1
fi
LIST="$1"
OUT_ROOT="${2:-}"

TIME=$(sed -nE 's/^# slurm-time: *([0-9:]+).*/\1/p' "$LIST")
GPUS=$(sed -nE 's/^# slurm-gpus: *([0-9]+).*/\1/p' "$LIST")
if [ -z "$TIME" ] || [ -z "$GPUS" ]; then
  echo "$LIST needs '# slurm-time:' and '# slurm-gpus:' header lines" >&2
  exit 1
fi
CPUS=$((GPUS * 20))
EXTRA_ARGS=""
[ -n "$OUT_ROOT" ] && EXTRA_ARGS="--out-root $OUT_ROOT"

mkdir -p logs
JOB_NAME="$(basename "$(dirname "$LIST")")-$(basename "$LIST" .txt)"
sbatch --parsable \
  --account="$ACCOUNT" --qos=acc_ehpc --time="$TIME" \
  --gres="gpu:$GPUS" --cpus-per-task="$CPUS" --ntasks=1 --nodes=1 \
  --job-name="$JOB_NAME" \
  --output="logs/%x-%j.out" --error="logs/%x-%j.err" \
  --export=ALL,EXP="$LIST",SCRIPT=scripts/run_model_experiments,EXTRA_ARGS="$EXTRA_ARGS",REMOTE_DIR="$REMOTE_DIR",HF_CACHE="$HF_CACHE" \
  cluster/run.sbatch
