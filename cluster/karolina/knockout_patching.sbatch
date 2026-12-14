#!/bin/bash
# Karolina wrapper for run_knockout_patching.sh (attention knockout / patching,
# tab:knockout_patching). Submit from $K_REMOTE_DIR on a login node:
#
#   source cluster/karolina/env.sh && mkdir -p logs
#   sbatch --account="$K_ACCOUNT" cluster/karolina/knockout_patching.sbatch
#   # optional: --export=ALL,N=200,OUT=...,DTYPE=float32,CHECK_ONLY=1,OVERWRITE=1
#
# Push the inputs first, from the laptop: cluster/karolina/sync.sh code,
# cluster/karolina/sync.sh data clevrer, cluster/karolina/sync.sh knockout.
# Model download (login node): cluster/karolina/setup.sh config/experiments/ablation-full/swap-detect-clevrer-qwen3-vl-8b-prompt-a.yaml
#SBATCH --job-name=knockout-patching
#SBATCH --partition=qgpu
#SBATCH --gpus=1
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source cluster/karolina/env.sh
cd "$K_REMOTE_DIR"

# No module purge: it breaks the subsequent load on Karolina (see setup.sh).
module load "$K_PYTHON_MODULE"

export HF_HOME="$K_HF_CACHE"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

bash run_knockout_patching.sh
