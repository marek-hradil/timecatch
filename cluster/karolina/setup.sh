#!/bin/bash
# Karolina login node (has internet). Downloads the HF models used by the given configs.
#   cluster/karolina/setup.sh config/experiments/flip/*.yaml
#
# No venv: PyPI vllm wheels need glibc >= 2.31 and Karolina runs Rocky 8 (glibc 2.28),
# so we use IT4I's prebuilt module, which already has every package the eval scripts import.
# Do not `module purge` first: on Karolina it makes the subsequent `module load` silently fail.
set -euo pipefail
cd "$(dirname "$0")/../.."
source cluster/karolina/env.sh
module load "$K_PYTHON_MODULE"

export HF_HOME="$K_HF_CACHE"
mkdir -p "$HF_HOME"
for exp in "$@"; do
  model_key=$(python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['model'])" "$exp")
  python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['path'])" "config/models/$model_key.yaml"
done | sort -u | while read -r repo; do
  echo "→ hf download $repo"
  hf download "$repo" >/dev/null
done
echo "setup done"
