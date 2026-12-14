#!/bin/bash
# Run the video-mode subset evaluation (swap detect + localize, first 500
# scenarios per dataset) sequentially on a single-GPU machine, e.g. a RunPod pod.
# The cluster equivalent is cluster/run_matrix_video_subset.sh <model>.
#
# Usage:
#   bash run_video_subset.sh                       # all 5 models
#   bash run_video_subset.sh gemma-4-e4b-video     # one model
#   SMOKE=1 bash run_video_subset.sh               # 8 MTL-AQA scenarios per task, to check every model loads
set -uo pipefail
cd "$(dirname "$0")"

MODELS=("$@")
[ ${#MODELS[@]} -eq 0 ] && MODELS=(qwen3-vl-8b-video-dup qwen2-5-vl-7b-video-dup intern-vl-3-video intern-vl-3-5-video gemma-4-e4b-video)
TASKS=(swap-detect swap-localize)
DATASETS=(clevrer craft drive-lm mtl-aqa)
OUT=outputs-video-subset
# Smoke: MTL-AQA only (both tasks), so each model loads twice instead of 8 times.
[ "${SMOKE:-0}" = 1 ] && { OUT=outputs-video-subset-smoke; DATASETS=(mtl-aqa); }

export VLLM_ENABLE_V1_MULTIPROCESSING=0   # avoids InternVL3.5 init deadlock (see cluster/run.sbatch)
mkdir -p logs-video-subset

for model in "${MODELS[@]}"; do
  for task in "${TASKS[@]}"; do
    for ds in "${DATASETS[@]}"; do
      yaml="config/experiments/video-subset/${task}-${ds}-${model}.yaml"
      [ -f "$yaml" ] || { echo "MISSING $yaml" >&2; continue; }
      cfg="$yaml"
      if [ "${SMOKE:-0}" = 1 ]; then
        cfg=$(mktemp -t smoke-XXXX).yaml
        sed -e 's/^limit: .*/limit: 8/' -e "s/^out_dir: .*/out_dir: $OUT/" "$yaml" > "$cfg"
      fi
      echo "=== $(date +%H:%M:%S) $model $task $ds"
      python "scripts/${task/-/_}.py" "$cfg" > "logs-video-subset/${task}-${ds}-${model}.log" 2>&1 \
        || echo "  FAILED (see logs-video-subset/${task}-${ds}-${model}.log)"
    done
  done

  dest="results/video-subset/${model}"
  [ "${SMOKE:-0}" = 1 ] && dest="results/video-subset-smoke/${model}"
  mkdir -p "$dest"
  for task in swap_detect swap_localize; do
    for ds in "${DATASETS[@]}"; do
      latest=$(ls -td "$OUT/${task}_${ds}_${model}_"* 2>/dev/null | head -1)
      if [ -n "$latest" ] && [ -f "$latest/results.csv" ]; then
        cp "$latest/results.csv" "$dest/${task}_${ds}.csv"
        echo "  $dest/${task}_${ds}.csv ($(($(wc -l < "$latest/results.csv") - 1)) rows)"
      else
        echo "  ${task}_${ds} MISSING for $model"
      fi
    done
  done
done
