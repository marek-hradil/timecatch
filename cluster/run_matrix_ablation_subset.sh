#!/bin/bash
# Submit the unified Qwen3-VL-8B swap-detect ablations (prompt A–E, few-shot,
# thinking), poll until done, collect results. CFG_DIR picks the config set:
#   ablation-subset (default): first 500 scenarios of the full-run order
#   ablation-full:             whole datasets
# Usage (on the cluster login node):
#   bash cluster/run_matrix_ablation_subset.sh            # all conditions
#   bash cluster/run_matrix_ablation_subset.sh thinking   # only configs matching *thinking*
#   CFG_DIR=ablation-full bash cluster/run_matrix_ablation_subset.sh
set -uo pipefail
cd "$(dirname "$0")/.."
source cluster/env.sh

FILTER="${1:-}"
SET="${CFG_DIR:-ablation-subset}"
CFG_DIR="config/experiments/$SET"
OUT_DIR="outputs-$SET"          # must match out_dir in the configs
RESULTS_DIR="$REMOTE_DIR/results-$SET"

declare -a yamls=()
for yaml in "$CFG_DIR"/*.yaml; do
  [[ -z "$FILTER" || "$(basename "$yaml")" == *"$FILTER"* ]] && yamls+=("$yaml")
done

echo "=== submitting ${#yamls[@]} jobs ($SET, filter='${FILTER}') ==="
declare -A jobs
for yaml in "${yamls[@]}"; do
  name=$(basename "$yaml" .yaml)
  jobid=$(bash cluster/submit.sh "$yaml" 2>&1)
  jobs[$name]=$jobid
  echo "  $name → $jobid"
done

echo ""
echo "=== polling every 30s until all complete ==="
prev=""
start=$(date +%s)
while true; do
  remaining=0
  running=0
  for name in "${!jobs[@]}"; do
    state=$(squeue -u $USER -j "${jobs[$name]}" -h -o %T 2>/dev/null || true)
    if [ -n "$state" ]; then
      remaining=$((remaining + 1))
      [ "$state" = "RUNNING" ] && running=$((running + 1))
    fi
  done
  elapsed=$(( $(date +%s) - start ))
  status="$(date +%H:%M:%S) elapsed=${elapsed}s remaining=${remaining}/${#jobs[@]} running=${running}"
  if [ "$status" != "$prev" ]; then
    echo "$status"
    prev="$status"
  fi
  [ $remaining -eq 0 ] && break
  sleep 30
done

echo ""
echo "=== final sacct ==="
for name in "${!jobs[@]}"; do
  jid=${jobs[$name]}
  result=$(sacct -j "$jid" -X --format=State,ExitCode,Elapsed --noheader 2>/dev/null | head -1 | tr -s ' ')
  echo "  $name [$jid] $result"
done

echo ""
echo "=== collecting results into $RESULTS_DIR ==="
# Flat layout: swap_detect_<ds>_<model>_<suffix>.csv (see scripts/collect_outputs.py).
mkdir -p "$RESULTS_DIR"
python3 scripts/collect_outputs.py "$SET" --src "$OUT_DIR" --dest "$RESULTS_DIR"

echo "DONE."
echo "To pull results to laptop:"
echo "  rsync -avz $CLUSTER_TRANSFER_HOST:$RESULTS_DIR/ ./results/$SET/"
