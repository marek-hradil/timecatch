#!/bin/bash
# Laptop side. Push code (+ optionally datasets) to Karolina, or pull outputs back.
#   cluster/karolina/sync.sh code                      # code + configs only
#   cluster/karolina/sync.sh data [clevrer craft ...]  # datasets (default: the 4 main ones)
#   cluster/karolina/sync.sh knockout                  # LoRA adapter + CLEVRER held-out manifest
#   cluster/karolina/sync.sh pull [outputs-flip]       # pull an output dir back into ./
set -euo pipefail
cd "$(dirname "$0")/../.."
source cluster/karolina/env.sh
DEST="$K_USER@$K_HOST"
# Karolina has rsync 3.1.3 (no --mkpath), so create target dirs over ssh first.
rmkdir() { ssh "$DEST" "mkdir -p '$1'"; }

case "${1:-code}" in
  code)
    rmkdir "$K_REMOTE_DIR"
    rsync -avz \
      --exclude .venv --exclude .venv-finetune --exclude .git --exclude __pycache__ --exclude .DS_Store \
      --exclude /datasets --exclude /results --exclude '/outputs*' --exclude /logs \
      --exclude /failures --exclude /models --exclude /checkpoints \
      --exclude /paper --exclude /poster --exclude /figures --exclude /annotation-tool \
      --exclude '/cluster/wheels*' --exclude /cluster/hf_cache --exclude /cluster/bin \
      --exclude /cluster/env.sh \
      ./ "$DEST:$K_REMOTE_DIR/"
    ;;
  data)
    shift
    keys=("$@"); [ ${#keys[@]} -eq 0 ] && keys=(clevrer craft drive-lm mtl-aqa)
    for k in "${keys[@]}"; do
      path=$(sed -n 's/^path:[[:space:]]*//p' "config/datasets/$k.yaml")
      echo "→ $k ($path)"
      manifest=$(sed -n 's/^manifest:[[:space:]]*//p' "config/datasets/$k.yaml")
      rmkdir "$K_REMOTE_DIR/$path"
      # Only the manifest and the frames it references (~10% of the raw dataset dirs).
      python3 -c "
import json, sys
m = json.load(open(sys.argv[1] + '/' + sys.argv[2]))
print(sys.argv[2])
print('\\n'.join(sorted({p for e in m for p in e['scene_paths']})))
" "$path" "$manifest" > /tmp/timecatch-files-$k.txt
      # One tar stream instead of rsync: tens of thousands of small JPEGs make per-file rsync slow.
      COPYFILE_DISABLE=1 tar --no-xattrs -C "$path" -cf - -T /tmp/timecatch-files-$k.txt \
        | ssh "$DEST" "tar -C '$K_REMOTE_DIR/$path' -xf -"
      echo "  $(($(wc -l < /tmp/timecatch-files-$k.txt))) files sent"
    done
    ;;
  knockout)
    # Inputs of run_knockout_patching.sh that `code` and `data` leave out: the adapter
    # (/checkpoints is excluded from code) and the held-out manifest (data ships only
    # scenes_filtered.json; the held-out frames are a subset of it, so run `data clevrer` too).
    adapter=checkpoints/qwen3-vl-8b-lora-swap-detect-clevrer/checkpoint-714
    rmkdir "$K_REMOTE_DIR/$adapter"
    rsync -avz "$adapter/adapter_config.json" "$adapter/adapter_model.safetensors" "$DEST:$K_REMOTE_DIR/$adapter/"
    rmkdir "$K_REMOTE_DIR/datasets/CLEVRER"
    rsync -avz datasets/CLEVRER/scenes_finetune_heldout.json "$DEST:$K_REMOTE_DIR/datasets/CLEVRER/"
    ;;
  pull)
    dir="${2:-outputs-flip}"
    rsync -avz "$DEST:$K_REMOTE_DIR/$dir/" "./$dir/"
    ;;
  *) echo "usage: $0 code|data [keys...]|knockout|pull [dir]" >&2; exit 1 ;;
esac
