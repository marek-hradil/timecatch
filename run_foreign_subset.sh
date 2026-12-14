#!/bin/bash
# Frame-level anomaly with a foreign-frame replacement (corruption: foreign),
# Qwen3-VL-8B, image mode. Single-GPU, sequential. CFG_DIR picks the config set:
#   foreign-subset (default, 500/dataset), foreign-named-subset (100/dataset, the paper's
#   prompts), foreign-named-full (whole datasets).
# Usage: [CFG_DIR=foreign-named-full] bash run_foreign_subset.sh   (SMOKE=1: MTL-AQA only, 8 scenarios)
set -uo pipefail
cd "$(dirname "$0")"
MODEL=qwen3-vl-8b
DATASETS=(clevrer craft drive-lm mtl-aqa)
OUT=outputs-${CFG_DIR:-foreign-subset}
[ "${SMOKE:-0}" = 1 ] && { OUT=outputs-${CFG_DIR:-foreign-subset}-smoke; DATASETS=(mtl-aqa); }
LOGS=logs-${CFG_DIR:-foreign-subset}; mkdir -p "$LOGS"
for task in detect localize; do
  for ds in "${DATASETS[@]}"; do
    cfg="config/experiments/${CFG_DIR:-foreign-subset}/corrupt-${task}-${ds}-${MODEL}.yaml"
    if [ "${SMOKE:-0}" = 1 ]; then
      tmp=$(mktemp -t smoke-XXXX).yaml
      { sed -e '/^limit: /d' -e "s/^out_dir: .*/out_dir: $OUT/" "$cfg"; echo "limit: 8"; } > "$tmp"; cfg="$tmp"
    fi
    echo "=== $(date +%H:%M:%S) corrupt-$task $ds"
    python "scripts/corrupt_${task}.py" "$cfg" > "$LOGS/corrupt-${task}-${ds}.log" 2>&1 \
      || echo "  FAILED (see $LOGS/corrupt-${task}-${ds}.log)"
  done
done
dest="results/${CFG_DIR:-foreign-subset}/${MODEL}"; [ "${SMOKE:-0}" = 1 ] && dest="results/${CFG_DIR:-foreign-subset}-smoke/${MODEL}"
mkdir -p "$dest"
for task in detect localize; do
  for ds in "${DATASETS[@]}"; do
    latest=$(ls -td "$OUT/corrupt_${task}_${ds}_${MODEL}_"* 2>/dev/null | head -1)
    if [ -n "$latest" ] && [ -f "$latest/results.csv" ]; then
      cp "$latest/results.csv" "$dest/corrupt_${task}_${ds}.csv"
      echo "  $dest/corrupt_${task}_${ds}.csv ($(($(wc -l < "$latest/results.csv") - 1)) rows)"
    else
      echo "  corrupt_${task}_${ds} MISSING"
    fi
  done
done
echo ALL_DONE
