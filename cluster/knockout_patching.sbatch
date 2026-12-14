#!/bin/bash
# BSC wrapper for run_knockout_patching.sh (attention knockout / patching,
# tab:knockout_patching). Uses the vLLM eval venv (.venv) for torch + transformers;
# vLLM itself is not used. Account and QoS come from the command line:
#
#   source cluster/env.sh && mkdir -p logs
#   sbatch --account="$ACCOUNT" --qos=acc_ehpc \
#     --export=ALL,REMOTE_DIR="$REMOTE_DIR",HF_CACHE="$HF_CACHE" cluster/knockout_patching.sbatch
#   # optional in --export: ADAPTER=..., N=200, OUT=..., DTYPE=float32, CHECK_ONLY=1, OVERWRITE=1
#
# Prerequisites in $REMOTE_DIR: .venv (cluster/prepare.sh), the adapter under
# checkpoints/qwen3-vl-8b-lora-swap-detect-clevrer/checkpoint-714/, CLEVRER frames
# + datasets/CLEVRER/scenes_finetune_heldout.json; Qwen/Qwen3-VL-8B-Instruct in $HF_CACHE.
# Timing: 13.7 s/scene on an 80 GB pod GPU (~3.8 h for 999 scenes); the limit allows ~3x that.
#SBATCH --job-name=knockout-patching
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "$REMOTE_DIR"

module purge
module load oneapi hdf5 python sqlite3/3.45.2-gcc nvidia-hpc-sdk/25.3
source .venv/bin/activate
unset PYTHONHOME PYTHONPATH

# Same CUDA forward-compat logic as cluster/run.sbatch: the shim is needed only
# when the node's native driver is older than CUDA 12.8.
NATIVE_CUDA_VER=$(nvidia-smi 2>/dev/null | grep -oE "CUDA Version: [0-9]+\.[0-9]+" | grep -oE "[0-9]+\.[0-9]+" | head -1)
if [ -n "$NATIVE_CUDA_VER" ] && awk "BEGIN{exit !($NATIVE_CUDA_VER < 12.8)}"; then
  echo "Native driver reports CUDA $NATIVE_CUDA_VER < 12.8 -- using forward-compat shim"
  export LD_LIBRARY_PATH="/apps/ACC/NVIDIA-HPC-SDK/25.3/Linux_x86_64/25.3/cuda/12.8/compat:${LD_LIBRARY_PATH:-}"
else
  echo "Native driver reports CUDA ${NATIVE_CUDA_VER:-unknown} >= 12.8 -- skipping forward-compat shim"
fi
export CC=gcc
export CXX=g++

export HF_HOME="$HF_CACHE"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

srun bash run_knockout_patching.sh
