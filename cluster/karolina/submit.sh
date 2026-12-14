#!/bin/bash
# Karolina login node. Submit one or more experiment configs.
#   cluster/karolina/submit.sh config/experiments/flip/*.yaml
# Per-config overrides (all optional) under `slurm:` in the YAML:
#   partition (default qgpu; qgpu_exp for <=1h tests), time, gpus
set -euo pipefail
cd "$(dirname "$0")/../.."
source cluster/karolina/env.sh
module load "$K_PYTHON_MODULE"

[ $# -ge 1 ] || { echo "usage: $0 <exp.yaml>..." >&2; exit 1; }
mkdir -p logs
for EXP in "$@"; do
  read -r SCRIPT PARTITION TIME GPUS < <(python - "$EXP" <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1])); s = c.get("slurm") or {}
print(c["script"], s.get("partition", "qgpu"), s.get("time", "01:00:00"), s.get("gpus", 1))
PY
)
  JOB=$(sbatch --parsable \
    --account="$K_ACCOUNT" --partition="$PARTITION" --time="$TIME" --gpus="$GPUS" \
    --job-name="$(basename "$EXP" .yaml)" \
    --output="logs/%x-%j.out" --error="logs/%x-%j.err" \
    --export=ALL,EXP="$EXP",SCRIPT="$SCRIPT",K_REMOTE_DIR="$K_REMOTE_DIR",K_HF_CACHE="$K_HF_CACHE",K_PYTHON_MODULE="$K_PYTHON_MODULE" \
    cluster/karolina/run.sbatch)
  echo "$JOB  $EXP  ($PARTITION, $TIME, ${GPUS} GPU)"
done
