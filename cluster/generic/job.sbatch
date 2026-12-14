#!/bin/bash
# Job body for cluster/generic/submit.sh (sbatch flags come from there). Runs either
# one experiment config (EXP, SCRIPT) or a runner script (RUNNER, e.g. run_knockout_patching.sh).
set -euo pipefail
cd "$G_REMOTE_DIR"
[ -n "${G_MODULES:-}" ] && eval "$G_MODULES"
source .venv/bin/activate

export HF_HOME="$G_HF_HOME"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
# EngineCore subprocess off: avoids the IPC deadlock on InternVL3.5 init (see cluster/run.sbatch).
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
echo "commit $(git rev-parse --short HEAD 2>/dev/null || echo n/a)  host $(hostname)  start $(date '+%F %T')"

if [ -n "${RUNNER:-}" ]; then
  bash "$RUNNER"
else
  python "scripts/${SCRIPT#scripts/}.py" "$EXP"
fi
echo "end $(date '+%F %T')"
