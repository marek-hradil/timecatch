#!/bin/bash
# Step 2 (laptop). Put the code and the data bundle on the cluster:
#   1. refuses if code files have uncommitted changes, or HEAD is not pushed
#      (the cluster checks out that exact commit; FORCE=1 skips the checks)
#   2. code: git clone / fetch + checkout of the laptop's HEAD (G_CODE_VIA=git), or an
#      rsync of the tracked files (G_CODE_VIA=rsync, for clusters without GitHub access)
#   3. uploads the bundle from pack.sh and extracts it in the repo root (SKIP_BUNDLE=1 skips)
#   4. copies cluster/generic/env.sh (gitignored) so the cluster-side scripts use the same settings
#
# Usage: cluster/generic/push.sh [bundle.tar]     (default: bundle/timecatch-data.tar)
set -euo pipefail
cd "$(dirname "$0")/../.."
[ -f cluster/generic/env.sh ] || { echo "copy cluster/generic/env.sh.example to cluster/generic/env.sh first" >&2; exit 1; }
source cluster/generic/env.sh

BUNDLE="${1:-bundle/timecatch-data.tar}"
COMMIT=$(git rev-parse HEAD)
URL="${G_GIT_URL:-$(git remote get-url origin)}"
CODE_PATHS=(':(glob)*.py' ':(glob)*.sh' config cluster scripts plotting pyproject.toml)

if [ -z "${FORCE:-}" ]; then
  dirty=$(git status --porcelain -- "${CODE_PATHS[@]}")
  if [ -n "$dirty" ]; then
    echo "uncommitted or untracked code (the cluster would not get it):" >&2
    echo "$dirty" | head -20 >&2
    echo "commit it first, or FORCE=1 to push HEAD anyway" >&2
    exit 1
  fi
  if [ "${G_CODE_VIA:-git}" = git ]; then
    git fetch --quiet
    git branch -r --contains "$COMMIT" | grep -q . \
      || { echo "HEAD $COMMIT is not on any remote branch: git push first" >&2; exit 1; }
  fi
fi

echo "[1/3] code @ ${COMMIT:0:10} → $G_HOST:$G_REMOTE_DIR (via ${G_CODE_VIA:-git})"
if [ "${G_CODE_VIA:-git}" = rsync ]; then
  ssh "$G_HOST" "mkdir -p '$G_REMOTE_DIR'"
  git ls-files -z | rsync -az --from0 --files-from=- ./ "$G_HOST:$G_REMOTE_DIR/"
else
  ssh "$G_HOST" bash -s -- "$URL" "$G_REMOTE_DIR" "$COMMIT" <<'SH'
set -euo pipefail
url=$1; dir=$2; commit=$3
if [ -d "$dir/.git" ]; then
  git -C "$dir" fetch --quiet origin
else
  git clone --quiet "$url" "$dir"
fi
git -C "$dir" checkout --quiet "$commit"
echo "  checked out $(git -C "$dir" rev-parse --short HEAD)"
SH
fi

echo "[2/3] settings → $G_REMOTE_DIR/cluster/generic/env.sh"
scp -q cluster/generic/env.sh "$G_HOST:$G_REMOTE_DIR/cluster/generic/env.sh"

if [ -z "${SKIP_BUNDLE:-}" ]; then
  [ -f "$BUNDLE" ] || { echo "no $BUNDLE: run cluster/generic/pack.sh first (or SKIP_BUNDLE=1)" >&2; exit 1; }
  echo "[3/3] data bundle $(du -h "$BUNDLE" | cut -f1) → cluster, extract in repo root"
  scp "$BUNDLE" "$G_HOST:$G_REMOTE_DIR/.timecatch-data.tar"
  ssh "$G_HOST" "cd '$G_REMOTE_DIR' && tar -xf .timecatch-data.tar && rm .timecatch-data.tar && echo '  extracted'"
else
  echo "[3/3] bundle skipped"
fi
echo "next (on the cluster login node): cd $G_REMOTE_DIR && bash cluster/generic/setup.sh"
