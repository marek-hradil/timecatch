#!/bin/bash
# Compute-node job body. SBATCH options come from cluster/karolina/submit.sh.
set -euo pipefail
cd "$K_REMOTE_DIR"

# No module purge: it breaks the subsequent load on Karolina (see setup.sh).
module load "$K_PYTHON_MODULE"

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true

export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
# Avoids the EngineCore IPC deadlock seen on InternVL3.5 init (see cluster/run.sbatch).
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export HF_HOME="$K_HF_CACHE"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

# Experiment configs give `script: scripts/<name>`; accept a bare <name> too.
SCRIPT="scripts/${SCRIPT#scripts/}"
python "${SCRIPT}.py" "$EXP" ${EXTRA_ARGS:-}
