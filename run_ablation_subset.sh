#!/bin/bash
# Run the unified Qwen3-VL-8B swap-detect ablations (prompt A–E, few-shot,
# thinking with a 1024-token budget) on the first 500 scenarios of the full-run
# order, sequentially on a single-GPU machine, e.g. a RunPod pod.
# The cluster equivalent is cluster/run_matrix_ablation_subset.sh.
#
# Usage:
#   bash run_ablation_subset.sh                 # all 28 configs
#   bash run_ablation_subset.sh thinking        # only configs matching *thinking*
#   SMOKE=1 bash run_ablation_subset.sh         # 4 MTL-AQA scenarios per config
set -uo pipefail
cd "$(dirname "$0")"

FILTER="${1:-}"
CFG_DIR=config/experiments/ablation-subset
OUT=outputs-ablation-subset
DEST=results/ablation-subset
if [ "${SMOKE:-0}" = 1 ]; then OUT=outputs-ablation-subset-smoke; DEST=results/ablation-subset-smoke; fi

export VLLM_ENABLE_V1_MULTIPROCESSING=0
mkdir -p logs-ablation-subset "$DEST"

# Cheap runs first, thinking last: a budget/stock interruption loses the least.
mapfile -t yamls < <(ls "$CFG_DIR"/*.yaml | grep -v thinking; ls "$CFG_DIR"/*thinking*.yaml)
for yaml in "${yamls[@]}"; do
  name=$(basename "$yaml" .yaml)
  [[ -n "$FILTER" && "$name" != *"$FILTER"* ]] && continue
  [[ "${SMOKE:-0}" = 1 && "$name" != *mtl-aqa* ]] && continue
  cfg="$yaml"
  if [ "${SMOKE:-0}" = 1 ]; then
    cfg=$(mktemp -t smoke-XXXX).yaml
    sed -e 's/^limit: .*/limit: 4/' -e "s/^out_dir: .*/out_dir: $OUT/" "$yaml" > "$cfg"
  fi
  echo "=== $(date +%H:%M:%S) START $name"
  if python scripts/swap_detect.py "$cfg" > "logs-ablation-subset/$name.log" 2>&1; then
    echo "=== $(date +%H:%M:%S) OK $name"
  else
    echo "=== $(date +%H:%M:%S) FAILED $name (see logs-ablation-subset/$name.log)"
  fi
done

# Collect: output dirs are swap_detect_<ds>_<model>_<suffix>_<timestamp>.
for ds in clevrer craft drive-lm mtl-aqa; do
  for tag in qwen3-vl-8b_prompt-a qwen3-vl-8b_prompt-b qwen3-vl-8b_prompt-c qwen3-vl-8b_prompt-d \
             qwen3-vl-8b_prompt-e qwen3-vl-8b_few-shot qwen3-vl-8b-thinking_thinking; do
    latest=$(ls -td "$OUT"/swap_detect_${ds}_${tag}_* 2>/dev/null | head -1)
    [ -n "$latest" ] && [ -f "$latest/results.csv" ] || continue
    cp "$latest/results.csv" "$DEST/swap_detect_${ds}_${tag}.csv"
    [ -f "$latest/thinking.csv" ] && cp "$latest/thinking.csv" "$DEST/thinking_${ds}_${tag}.csv"
    echo "  $DEST/swap_detect_${ds}_${tag}.csv ($(($(wc -l < "$latest/results.csv") - 1)) rows)"
  done
done
echo ALL_DONE
