#!/bin/bash
# Step 3 (cluster login node, needs internet). Prepare the environment once:
#   1. .venv with cluster/requirements.txt (vLLM 0.19.1) + cluster/generic/constraints.txt
#   2. download every HF model the requested sets use into $G_HF_HOME
#   3. check that every manifest and referenced frame is present (from push.sh's bundle)
# Gated models need a token first: `hf auth login` (or export HF_TOKEN).
#
# Usage: bash cluster/generic/setup.sh [set ...]
#   sets: ablation-full video-full foreign-named-full knockout (default: all four)
#   SKIP_PIP=1 / SKIP_MODELS=1 skip steps 1 / 2.
set -euo pipefail
cd "$(dirname "$0")/../.."
source cluster/generic/env.sh
SETS=("$@")
[ ${#SETS[@]} -eq 0 ] && SETS=(ablation-full video-full foreign-named-full knockout)
[ -n "${G_MODULES:-}" ] && eval "$G_MODULES"

if [ -z "${SKIP_PIP:-}" ]; then
  echo "[1/3] python env (.venv)"
  [ -d .venv ] || "${G_PYTHON:-python3}" -m venv .venv
  source .venv/bin/activate
  pip install --quiet --upgrade pip
  pip install -r cluster/requirements.txt -c cluster/generic/constraints.txt
else
  source .venv/bin/activate
fi
python -c "import vllm, transformers, torch; print(f'  vllm {vllm.__version__}, transformers {transformers.__version__}, torch {torch.__version__}')"

echo "[2/3] models → $G_HF_HOME"
export HF_HOME="$G_HF_HOME"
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

echo "[3/3] data check"
python - <<'PY'
import json, os, re, sys
bad = 0
for key in ["clevrer", "craft", "drive-lm", "mtl-aqa", "clevrer-finetune-heldout"]:
    cfg = open(f"config/datasets/{key}.yaml").read()
    root = re.search(r"^path:\s*(\S+)", cfg, re.M).group(1)
    manifest = os.path.join(root, re.search(r"^manifest:\s*(\S+)", cfg, re.M).group(1))
    if not os.path.isfile(manifest):
        print(f"  MISSING {manifest}"); bad += 1; continue
    entries = json.load(open(manifest))
    missing = sum(not os.path.isfile(os.path.join(root, p)) for e in entries for p in e["scene_paths"])
    print(f"  {key:26} {len(entries):5} scenes, {missing} missing frames")
    bad += missing > 0
adapter = "checkpoints/qwen3-vl-8b-lora-swap-detect-clevrer/checkpoint-714/adapter_model.safetensors"
print(f"  adapter {'ok' if os.path.isfile(adapter) else 'MISSING'}: {adapter}")
sys.exit(1 if bad else 0)
PY
echo "next: bash cluster/generic/submit.sh <set>   (SMOKE first: SMOKE=1 bash cluster/generic/submit.sh ablation-full)"
