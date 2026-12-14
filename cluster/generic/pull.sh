#!/bin/bash
# Step 6 (laptop). Copy collected results (and the job logs) back from the cluster.
#
# Usage: cluster/generic/pull.sh [results-subdir ...]
#   default: ablation-full video-full foreign-named-full knockout-patching-full
#   LOGS=1 also pulls logs/ (job stdout/stderr) into logs-cluster/
set -euo pipefail
cd "$(dirname "$0")/../.."
source cluster/generic/env.sh
DIRS=("$@")
[ ${#DIRS[@]} -eq 0 ] && DIRS=(ablation-full video-full foreign-named-full knockout-patching-full)
for d in "${DIRS[@]}"; do
  if ssh "$G_HOST" "test -d '$G_REMOTE_DIR/results/$d'"; then
    echo "=== results/$d"
    mkdir -p "results/$d"
    rsync -az --info=stats1 "$G_HOST:$G_REMOTE_DIR/results/$d/" "results/$d/"
  else
    echo "=== results/$d: not on the cluster yet"
  fi
done
if [ -n "${LOGS:-}" ]; then
  mkdir -p logs-cluster
  rsync -az "$G_HOST:$G_REMOTE_DIR/logs/" logs-cluster/
  echo "job logs → logs-cluster/"
fi
