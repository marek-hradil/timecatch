#!/bin/bash
# Run the video-mode evaluation (swap detect + localize) sequentially on a
# single-GPU machine, e.g. a RunPod pod or one cluster allocation. CFG_DIR picks
# the config set: video-subset (default, first 500 scenarios per dataset) or
# video-full (whole datasets). Both cover all 5 paper models.
# The cluster equivalent is cluster/run_matrix_video_subset.sh <model>.
#
# Usage:
#   bash run_video_subset.sh                       # all 5 models
#   bash run_video_subset.sh gemma-4-e4b-video     # one model
#   CFG_DIR=video-full bash run_video_subset.sh qwen3-vl-8b-video-dup
#   SMOKE=1 bash run_video_subset.sh               # 8 MTL-AQA scenarios per task, to check every model loads
set -uo pipefail
cd "$(dirname "$0")"

MODELS=("$@")
[ ${#MODELS[@]} -eq 0 ] && MODELS=(qwen3-vl-8b-video-dup qwen2-5-vl-7b-video-dup intern-vl-3-video intern-vl-3-5-video gemma-4-e4b-video)
TASKS=(swap-detect swap-localize)
DATASETS=(clevrer craft drive-lm mtl-aqa)
SET="${CFG_DIR:-video-subset}"
OUT=outputs-$SET          # must match out_dir in the configs
DEST=results/$SET
LOGS=logs-$SET
# Smoke: MTL-AQA only (both tasks), so each model loads twice instead of 8 times.
[ "${SMOKE:-0}" = 1 ] && { OUT=$OUT-smoke; DEST=$DEST-smoke; DATASETS=(mtl-aqa); }

export VLLM_ENABLE_V1_MULTIPROCESSING=0   # avoids InternVL3.5 init deadlock (see cluster/run.sbatch)
mkdir -p "$LOGS"

for model in "${MODELS[@]}"; do
  for task in "${TASKS[@]}"; do
    for ds in "${DATASETS[@]}"; do
      yaml="config/experiments/$SET/${task}-${ds}-${model}.yaml"
      [ -f "$yaml" ] || { echo "MISSING $yaml" >&2; continue; }
      cfg="$yaml"
      if [ "${SMOKE:-0}" = 1 ]; then
        cfg=$(mktemp -t smoke-XXXX).yaml
        { sed -e '/^limit: /d' -e "s/^out_dir: .*/out_dir: $OUT/" "$yaml"; echo "limit: 8"; } > "$cfg"
      fi
      echo "=== $(date +%H:%M:%S) $model $task $ds"
      python "scripts/${task/-/_}.py" "$cfg" > "$LOGS/${task}-${ds}-${model}.log" 2>&1 \
        || echo "  FAILED (see $LOGS/${task}-${ds}-${model}.log)"
    done
  done
done

python scripts/collect_outputs.py "$SET" --src "$OUT" --dest "$DEST"
echo ALL_DONE
