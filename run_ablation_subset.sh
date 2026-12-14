#!/bin/bash
# Run the swap-detect ablations (prompts A–E, few-shot, thinking with a 1024-token
# budget) sequentially on a single-GPU machine, e.g. a RunPod pod or one cluster
# allocation. CFG_DIR picks the config set under config/experiments/:
#   ablation-subset (default): Qwen3-VL-8B, first 500 scenarios of the full-run order
#   ablation-full:             all 5 paper models, whole datasets (thinking only where
#                              the model has a native thinking mode: Qwen3-VL, Gemma-4,
#                              InternVL3.5)
# The cluster equivalent is cluster/run_matrix_ablation_subset.sh; for a generic SLURM
# cluster see cluster/generic/submit.sh.
#
# Usage:
#   bash run_ablation_subset.sh                         # every config of the set
#   CFG_DIR=ablation-full bash run_ablation_subset.sh gemma-4-e4b few-shot
#       # only configs whose name contains every filter word
#       # (note: "intern-vl-3" also matches intern-vl-3-5; use "intern-vl-3-prompt" etc.)
#   SMOKE=1 bash run_ablation_subset.sh                 # 4 MTL-AQA scenarios per config
set -uo pipefail
cd "$(dirname "$0")"

FILTERS=("$@")
SET="${CFG_DIR:-ablation-subset}"
CFG_DIR=config/experiments/$SET
OUT=outputs-$SET          # must match out_dir in the configs
DEST=results/$SET
LOGS=logs-$SET
if [ "${SMOKE:-0}" = 1 ]; then OUT=$OUT-smoke; DEST=$DEST-smoke; fi

export VLLM_ENABLE_V1_MULTIPROCESSING=0
mkdir -p "$LOGS" "$DEST"

matches() {
  local f
  for f in ${FILTERS[@]+"${FILTERS[@]}"}; do [[ "$1" == *"$f"* ]] || return 1; done
  return 0
}

# Cheap runs first, thinking last: a budget/stock interruption loses the least.
mapfile -t yamls < <(ls "$CFG_DIR"/*.yaml | grep -v thinking; ls "$CFG_DIR"/*thinking*.yaml 2>/dev/null)
for yaml in "${yamls[@]}"; do
  name=$(basename "$yaml" .yaml)
  matches "$name" || continue
  [[ "${SMOKE:-0}" = 1 && "$name" != *mtl-aqa* ]] && continue
  cfg="$yaml"
  if [ "${SMOKE:-0}" = 1 ]; then
    cfg=$(mktemp -t smoke-XXXX).yaml
    { sed -e '/^limit: /d' -e "s/^out_dir: .*/out_dir: $OUT/" "$yaml"; echo "limit: 4"; } > "$cfg"
  fi
  echo "=== $(date +%H:%M:%S) START $name"
  if python scripts/swap_detect.py "$cfg" > "$LOGS/$name.log" 2>&1; then
    echo "=== $(date +%H:%M:%S) OK $name"
  else
    echo "=== $(date +%H:%M:%S) FAILED $name (see $LOGS/$name.log)"
  fi
done

python scripts/collect_outputs.py "$SET" --src "$OUT" --dest "$DEST"
echo ALL_DONE
