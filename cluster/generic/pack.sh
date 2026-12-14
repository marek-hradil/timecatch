#!/bin/bash
# Step 1 (machine that has datasets/). Bundle what the GPU runs need but git does not carry:
#   - the dataset manifests the configs point at (config/datasets/<key>.yaml)
#   - only the frames those manifests reference (~1.7 GB of the ~17 GB dataset folders)
#   - the swap-detect LoRA adapter used by knockout/patching
# Paths inside the tar are repo-relative, so push.sh extracts it in the repo root.
#
# Usage: cluster/generic/pack.sh [out.tar]        (default: bundle/timecatch-data.tar)
#   DATASET_KEYS="clevrer craft" cluster/generic/pack.sh   # subset of datasets
set -euo pipefail
cd "$(dirname "$0")/../.."

OUT="${1:-bundle/timecatch-data.tar}"
KEYS="${DATASET_KEYS:-clevrer craft drive-lm mtl-aqa clevrer-finetune-heldout}"
ADAPTER=checkpoints/qwen3-vl-8b-lora-swap-detect-clevrer/checkpoint-714
mkdir -p "$(dirname "$OUT")"
list=$(mktemp)

python3 - "$list" $KEYS <<'PY'
import json, os, re, sys
out, keys = sys.argv[1], sys.argv[2:]
files, missing = set(), []
for key in keys:
    cfg = open(f"config/datasets/{key}.yaml").read()
    root = re.search(r"^path:\s*(\S+)", cfg, re.M).group(1)
    manifest = re.search(r"^manifest:\s*(\S+)", cfg, re.M).group(1)
    mpath = os.path.join(root, manifest)
    files.add(mpath)
    entries = json.load(open(mpath))
    n = 0
    for e in entries:
        for p in e["scene_paths"]:
            f = os.path.join(root, p)
            if f not in files:
                files.add(f); n += 1
                if not os.path.isfile(f):
                    missing.append(f)
    print(f"  {key:26} {mpath} ({len(entries)} scenes, {n} new frames)")
if missing:
    sys.exit(f"{len(missing)} referenced frames missing locally, e.g. {missing[:3]}")
open(out, "w").write("\n".join(sorted(files)) + "\n")
PY

for f in "$ADAPTER/adapter_config.json" "$ADAPTER/adapter_model.safetensors"; do
  if [ -f "$f" ]; then echo "$f" >> "$list"; else echo "  WARNING: $f missing; knockout/patching will not run" >&2; fi
done

echo "writing $OUT ($(wc -l < "$list" | tr -d ' ') files)"
# COPYFILE_DISABLE / --no-xattrs: no macOS ._* resource files or xattrs in the tar.
COPYFILE_DISABLE=1 tar --no-xattrs -cf "$OUT" -T "$list"
rm -f "$list"
du -h "$OUT" | cut -f1 | xargs echo "size:"
shasum -a 256 "$OUT" | cut -d' ' -f1 | xargs echo "sha256:"
cat <<EOF
next, either:
  a) put the tar where the cluster can fetch it, and set G_DATA_SOURCE (+ G_DATA_SHA256) in
     cluster/generic/env.sh; setup.sh on the cluster then downloads it. E.g. a private HF repo:
       hf repo create <user>/timecatch-data --repo-type dataset --private
       hf upload <user>/timecatch-data $OUT timecatch-data.tar --repo-type dataset
       G_DATA_SOURCE=hf://<user>/timecatch-data/timecatch-data.tar
     or scp it once to the cluster and set G_DATA_SOURCE to that path.
  b) from this machine: cluster/generic/push.sh $OUT
EOF
