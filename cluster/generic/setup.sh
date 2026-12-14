#!/bin/bash
# Step 3 (cluster login node, needs internet). Prepare everything once:
#   1. .venv with cluster/requirements.txt (vLLM 0.19.1) + cluster/generic/constraints.txt
#   2. data: if manifests/frames/adapter are missing, fetch the bundle made by pack.sh from
#      $G_DATA_SOURCE and extract it in the repo root (skipped when everything is present,
#      e.g. after push.sh uploaded it)
#   3. download every HF model the requested sets use into $G_HF_HOME
#   4. check that every manifest, referenced frame and the adapter are present
# Asks for a Hugging Face token (private data bundle, gated models) unless HF_TOKEN is set
# or a login already exists under $G_HF_HOME.
#
# Usage: bash cluster/generic/setup.sh [set ...]
#   sets: ablation-full video-full foreign-named-full knockout (default: all four)
#   SKIP_PIP=1 / SKIP_MODELS=1 skip steps 1 / 3.
set -euo pipefail
cd "$(dirname "$0")/../.."
[ -f cluster/generic/env.sh ] || { echo "copy cluster/generic/env.sh.example to cluster/generic/env.sh and fill it in" >&2; exit 1; }
source cluster/generic/env.sh
SETS=("$@")
[ ${#SETS[@]} -eq 0 ] && SETS=(ablation-full video-full foreign-named-full knockout)
[ -n "${G_MODULES:-}" ] && eval "$G_MODULES"
export HF_HOME="$G_HF_HOME"
if [ -n "${G_CACHE_DIR:-}" ]; then
  # pip/uv/HF-xet/vLLM caches default to ~/.cache: keep them off small HOME quotas (DTU: 30 GB).
  mkdir -p "$G_CACHE_DIR"
  export XDG_CACHE_HOME="$G_CACHE_DIR" PIP_CACHE_DIR="$G_CACHE_DIR/pip" UV_CACHE_DIR="$G_CACHE_DIR/uv"
  export UV_PYTHON_INSTALL_DIR="$G_CACHE_DIR/uv-python"
fi

check_data() {  # check_data [quiet]: exit 0 iff every manifest, frame and the adapter exist
  python - "${1:-}" <<'PY'
import json, os, re, sys
quiet = sys.argv[1] == "quiet"
bad = 0
for key in ["clevrer", "craft", "drive-lm", "mtl-aqa", "clevrer-finetune-heldout"]:
    cfg = open(f"config/datasets/{key}.yaml").read()
    root = re.search(r"^path:\s*(\S+)", cfg, re.M).group(1)
    manifest = os.path.join(root, re.search(r"^manifest:\s*(\S+)", cfg, re.M).group(1))
    if not os.path.isfile(manifest):
        quiet or print(f"  MISSING {manifest}"); bad += 1; continue
    entries = json.load(open(manifest))
    missing = sum(not os.path.isfile(os.path.join(root, p)) for e in entries for p in e["scene_paths"])
    quiet or print(f"  {key:26} {len(entries):5} scenes, {missing} missing frames")
    bad += missing > 0
adapter = "checkpoints/qwen3-vl-8b-lora-swap-detect-clevrer/checkpoint-714/adapter_model.safetensors"
ok = os.path.isfile(adapter)
quiet or print(f"  adapter {'ok' if ok else 'MISSING'}: {adapter}")
sys.exit(1 if bad or not ok else 0)
PY
}

fetch_data() {  # bundle from G_DATA_SOURCE -> extracted in the repo root
  local src="$G_DATA_SOURCE" tar=.timecatch-data.tar rest repo file
  echo "  fetching $src"
  case "$src" in
    hf://*)  # hf://<user>/<repo>/<file>: a (private) HF dataset repo
      rest=${src#hf://}; repo=${rest%/*}; file=${rest##*/}
      rm -rf .bundle-dl
      hf download "$repo" "$file" --repo-type dataset --local-dir .bundle-dl > /dev/null
      mv ".bundle-dl/$file" "$tar"; rm -rf .bundle-dl ;;
    http://*|https://*)
      curl -fL --retry 3 -o "$tar" "$src" ;;
    *)  # a path on the cluster's filesystem
      cp "$src" "$tar" ;;
  esac
  if [ -n "${G_DATA_SHA256:-}" ]; then
    local got
    got=$( (command -v sha256sum > /dev/null && sha256sum "$tar" || shasum -a 256 "$tar") | cut -d' ' -f1)
    [ "$got" = "$G_DATA_SHA256" ] || { echo "checksum mismatch ($got): $tar kept for inspection" >&2; exit 1; }
    echo "  sha256 ok"
  fi
  tar -xf "$tar"
  rm -f "$tar"
  echo "  extracted"
}

if [ -z "${SKIP_PIP:-}" ]; then
  echo "[1/4] python env (.venv, via ${G_VENV_TOOL:-venv})"
  if [ "${G_VENV_TOOL:-venv}" = uv ]; then
    # uv brings its own Python 3.12, so no cluster Python module is needed.
    if ! command -v uv > /dev/null; then
      curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
      export PATH="$HOME/.local/bin:$PATH"
    fi
    [ -d .venv ] || uv venv --python 3.12 .venv
    source .venv/bin/activate
    uv pip install -r cluster/requirements.txt -c cluster/generic/constraints.txt
  else
    [ -d .venv ] || "${G_PYTHON:-python3}" -m venv .venv
    source .venv/bin/activate
    pip install --quiet --upgrade pip
    pip install -r cluster/requirements.txt -c cluster/generic/constraints.txt
  fi
else
  source .venv/bin/activate
fi
python -c "import vllm, transformers, torch; print(f'  vllm {vllm.__version__}, transformers {transformers.__version__}, torch {torch.__version__}')"

# Token for the private data bundle / gated models, stored under $HF_HOME where jobs look too.
if [ -z "${HF_TOKEN:-}" ] && ! hf auth whoami > /dev/null 2>&1; then
  echo "  Hugging Face login needed (token stored in $HF_HOME)"
  hf auth login
fi

echo "[2/4] data"
if check_data quiet; then
  echo "  already present"
elif [ -n "${G_DATA_SOURCE:-}" ]; then
  fetch_data
else
  echo "  missing, and G_DATA_SOURCE is empty: set it in cluster/generic/env.sh (see pack.sh)" >&2
  exit 1
fi

echo "[3/4] models → $G_HF_HOME"
mkdir -p "$HF_HOME"
models=$(python - "${SETS[@]}" <<'PY'
import sys, yaml
from pathlib import Path
paths = set()
for s in sys.argv[1:]:
    if s == "knockout":
        paths.add("Qwen/Qwen3-VL-8B-Instruct"); continue
    for cfg in sorted(Path("config/experiments", s).glob("*.yaml")):
        model = yaml.safe_load(cfg.read_text())["model"]
        paths.add(yaml.safe_load(Path("config/models", f"{model}.yaml").read_text())["path"])
print("\n".join(sorted(paths)))
PY
)
for m in $models; do
  if [ -n "${SKIP_MODELS:-}" ]; then echo "  (skip) $m"; continue; fi
  echo "  hf download $m"
  hf download "$m" > /dev/null
done

echo "[4/4] data check"
check_data
echo "next: SMOKE=1 bash cluster/generic/submit.sh ablation-full   (then without SMOKE)"
