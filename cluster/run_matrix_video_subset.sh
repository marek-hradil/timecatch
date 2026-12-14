#!/bin/bash
# Submit all video-mode experiments (swap tasks) for ONE model, poll until done, collect results.
# CFG_DIR picks the config set: video-subset (default, first 500 scenarios) or video-full.
# Usage (on the cluster login node):
#   bash cluster/run_matrix_video_subset.sh qwen3-vl-8b-video-dup
#   CFG_DIR=video-full bash cluster/run_matrix_video_subset.sh qwen3-vl-8b-video-dup
set -uo pipefail
cd "$(dirname "$0")/.."
source cluster/env.sh

MODEL="${1:-}"
if [ -z "$MODEL" ]; then
  echo "Usage: $0 <model>   (e.g. qwen3-vl-8b-video-dup | gemma-4-e4b-video)" >&2
  exit 1
fi

SET="${CFG_DIR:-video-subset}"
OUT_DIR="outputs-$SET"          # must match out_dir in the configs
RESULTS_DIR="$REMOTE_DIR/results-${MODEL}-$SET"

declare -a tasks=(swap-detect swap-localize)
declare -a datasets=(clevrer craft drive-lm mtl-aqa)

declare -a yamls=()
for task in "${tasks[@]}"; do
  for ds in "${datasets[@]}"; do
    yamls+=("config/experiments/$SET/${task}-${ds}-${MODEL}.yaml")
  done
done

echo "=== submitting ${#yamls[@]} jobs for model=${MODEL} ($SET) ==="
declare -A jobs
for yaml in "${yamls[@]}"; do
  if [ ! -f "$yaml" ]; then
    echo "  SKIP (missing): $yaml" >&2
    continue
  fi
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
    jid=${jobs[$name]}
    state=$(squeue -u $USER -j "$jid" -h -o %T 2>/dev/null || true)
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
mkdir -p "$RESULTS_DIR"
for task in swap_detect swap_localize; do
  for ds in clevrer craft drive-lm mtl-aqa; do
    latest=$(ls -td "$OUT_DIR"/${task}_${ds}_${MODEL}_* 2>/dev/null | head -1)
    if [ -n "$latest" ] && [ -f "$latest/results.csv" ]; then
      cp "$latest/results.csv" "$RESULTS_DIR/${task}_${ds}.csv"
      rows=$(($(wc -l < "$latest/results.csv") - 1))
      echo "  ${task}_${ds}.csv ($rows rows) ← $latest"
    else
      echo "  ${task}_${ds}.csv MISSING (no matching dir in $OUT_DIR/)"
    fi
  done
done

echo ""
echo "=== $RESULTS_DIR contents ==="
ls -la "$RESULTS_DIR"
echo ""
echo "DONE."
echo "To pull results to laptop:"
echo "  rsync -avz $CLUSTER_TRANSFER_HOST:$RESULTS_DIR/ ./results/$SET/${MODEL}/"
