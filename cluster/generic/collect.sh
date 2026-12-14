#!/bin/bash
# Step 5 (cluster). Gather the newest run of every config into results/<set>/
# (scripts/collect_outputs.py; incomplete runs are flagged INCOMPLETE). Knockout
# writes straight to results/knockout-patching-full/ and needs no collecting.
#
# Usage: bash cluster/generic/collect.sh [set ...]
#   default sets: ablation-full video-full foreign-named-full
#   smoke runs:   bash cluster/generic/collect.sh ablation-full-smoke
set -euo pipefail
cd "$(dirname "$0")/../.."
SETS=("$@")
[ ${#SETS[@]} -eq 0 ] && SETS=(ablation-full video-full foreign-named-full)
for s in "${SETS[@]}"; do
  echo "=== $s"
  if [ -d "outputs-$s" ]; then
    python3 scripts/collect_outputs.py "$s"
  else
    echo "  no outputs-$s/ yet"
  fi
done
if command -v squeue > /dev/null; then
  echo "jobs still queued/running: $(squeue -h -u "$USER" | wc -l | tr -d ' ')"
fi
echo "next (laptop): cluster/generic/pull.sh"
