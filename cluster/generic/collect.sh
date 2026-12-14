#!/bin/bash
# Step 5 (cluster). Gather the newest run of every config into results/<set>/
# (scripts/collect_outputs.py): the parts of split configs are merged in order, and
# runs with missing or short parts are flagged INCOMPLETE. "knockout" concatenates the
# knockout/patching parts in results/knockout-patching-full/.
#
# Usage: bash cluster/generic/collect.sh [set ...]
#   default sets: ablation-full video-full foreign-named-full knockout
#   smoke runs:   bash cluster/generic/collect.sh ablation-full-smoke
set -euo pipefail
cd "$(dirname "$0")/../.."
SETS=("$@")
[ ${#SETS[@]} -eq 0 ] && SETS=(ablation-full video-full foreign-named-full knockout)
for s in "${SETS[@]}"; do
  echo "=== $s"
  if [ "$s" = knockout ]; then
    python3 scripts/collect_outputs.py knockout
  elif [ -d "outputs-$s" ]; then
    python3 scripts/collect_outputs.py "$s"
  else
    echo "  no outputs-$s/ yet"
  fi
done
if command -v squeue > /dev/null; then
  echo "jobs still queued/running: $(squeue -h -u "$USER" | wc -l | tr -d ' ')"
elif command -v bjobs > /dev/null; then
  echo "jobs still queued/running: $(bjobs -noheader 2>/dev/null | wc -l | tr -d ' ')"
fi
echo "next (laptop): cluster/generic/pull.sh"
