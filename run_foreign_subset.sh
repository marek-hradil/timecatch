#!/bin/bash
# Frame-level anomaly with a foreign-frame replacement (corruption: foreign), image
# mode. Single GPU, sequential. CFG_DIR picks the config set:
#   foreign-subset (default, Qwen3-VL-8B, 500/dataset), foreign-named-subset (Qwen3-VL-8B,
#   100/dataset, the paper's prompts), foreign-named-full (all 5 models, whole datasets).
# Usage:
#   [CFG_DIR=foreign-named-full] bash run_foreign_subset.sh [model ...]   (default: all 5 models;
#       models without configs in the set are skipped)
#   SMOKE=1 ...: MTL-AQA only, 8 scenarios
set -uo pipefail
cd "$(dirname "$0")"
MODELS=("$@")
[ ${#MODELS[@]} -eq 0 ] && MODELS=(qwen3-vl-8b qwen2-5-vl-7b gemma-4-e4b intern-vl-3 intern-vl-3-5)
DATASETS=(clevrer craft drive-lm mtl-aqa)
SET="${CFG_DIR:-foreign-subset}"
OUT=outputs-$SET          # must match out_dir in the configs
DEST=results/$SET
LOGS=logs-$SET
[ "${SMOKE:-0}" = 1 ] && { OUT=$OUT-smoke; DEST=$DEST-smoke; DATASETS=(mtl-aqa); }
export VLLM_ENABLE_V1_MULTIPROCESSING=0   # avoids InternVL3.5 init deadlock (see cluster/run.sbatch)
mkdir -p "$LOGS"
for model in "${MODELS[@]}"; do
  for task in detect localize; do
    for ds in "${DATASETS[@]}"; do
      cfg="config/experiments/$SET/corrupt-${task}-${ds}-${model}.yaml"
      [ -f "$cfg" ] || { echo "skip (no config): $cfg" >&2; continue; }
      if [ "${SMOKE:-0}" = 1 ]; then
        tmp=$(mktemp -t smoke-XXXX).yaml
        { sed -e '/^limit: /d' -e "s/^out_dir: .*/out_dir: $OUT/" "$cfg"; echo "limit: 8"; } > "$tmp"; cfg="$tmp"
      fi
      echo "=== $(date +%H:%M:%S) $model corrupt-$task $ds"
      python "scripts/corrupt_${task}.py" "$cfg" > "$LOGS/corrupt-${task}-${ds}-${model}.log" 2>&1 \
        || echo "  FAILED (see $LOGS/corrupt-${task}-${ds}-${model}.log)"
    done
  done
done
python scripts/collect_outputs.py "$SET" --src "$OUT" --dest "$DEST"
echo ALL_DONE
