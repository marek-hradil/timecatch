#!/bin/bash
# Job body for cluster/generic/submit.sh, for SLURM and LSF alike (scheduler flags come
# from submit.sh). Runs either one experiment config (EXP, SCRIPT) or a runner script
# (RUNNER, e.g. run_knockout_patching.sh), optionally only part SHARD=i/k of it. Settings are re-read from cluster/generic/env.sh,
# because LSF does not necessarily pass the submission environment through.
set -euo pipefail
cd "${G_REMOTE_DIR:-${SLURM_SUBMIT_DIR:-${LS_SUBCWD:-.}}}"
source cluster/generic/env.sh
cd "$G_REMOTE_DIR"
[ -n "${G_MODULES:-}" ] && eval "$G_MODULES"
source .venv/bin/activate

export HF_HOME="$G_HF_HOME"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
# Per-job copy of the remote-code modules (InternVL's trust_remote_code files). A shared
# $HF_HOME/modules is rewritten by every job at start-up, and parallel jobs then fail with
# "No module named 'transformers_modules.OpenGVLab'".
export HF_MODULES_CACHE="${TMPDIR:-/tmp}/hf_modules_${LSB_JOBID:-${SLURM_JOB_ID:-$$}}"
if [ -n "${G_CACHE_DIR:-}" ]; then
  # vLLM, torch.compile and Triton caches default to ~/.cache and ~/.triton (small HOME quotas).
  export XDG_CACHE_HOME="$G_CACHE_DIR"
  export TRITON_CACHE_DIR="$G_CACHE_DIR/triton"
  export TORCHINDUCTOR_CACHE_DIR="$G_CACHE_DIR/torchinductor"
fi
# EngineCore subprocess off: avoids the IPC deadlock on InternVL3.5 init (see cluster/run.sbatch).
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
echo "commit $(git rev-parse --short HEAD 2>/dev/null || echo n/a)  host $(hostname)  start $(date '+%F %T')"

if [ -n "${RUNNER:-}" ]; then
  bash "$RUNNER"
else
  # SHARD=i/k: only part i of k of the config's scenarios (sharding.py)
  python "scripts/${SCRIPT#scripts/}.py" "$EXP" ${SHARD:+--shard "$SHARD"}
fi
echo "end $(date '+%F %T')"
