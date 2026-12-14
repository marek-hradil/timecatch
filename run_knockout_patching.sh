#!/bin/bash
# Attention knockout / patching (tab:knockout_patching): Qwen3-VL-8B with the
# swap-detect LoRA (checkpoint-714) on the CLEVRER held-out split. Plain
# transformers on one GPU, no vLLM. Deterministic: predictions are p_yes > p_no.
#
# Scenes are the first N of the seed-42-shuffled held-out list, so N=999 (all
# held-out scenes) contains the paper's N=200 run as its first 200 scenes.
# Each scene is scored in order and with one adjacent pair swapped.
#
# Needs on the machine:
#   - HF model Qwen/Qwen3-VL-8B-Instruct (HF_HOME, or online access)
#   - datasets/CLEVRER/scenes_finetune_heldout.json and the frames it lists
#   - $ADAPTER/adapter_config.json and $ADAPTER/adapter_model.safetensors
#
# Usage:
#   bash run_knockout_patching.sh                      # all 999 held-out scenes
#   CHECK_ONLY=1 bash run_knockout_patching.sh         # self-checks on the first input, then exit
#   N=200 OUT=results/knockout-patching-n200/unified_knockout_patching_clevrer.csv bash run_knockout_patching.sh
# Env: ADAPTER, N, OUT, DTYPE (bfloat16|float32), OVERWRITE=1 to replace an existing OUT,
#      SHARD=i/k to score only part i of k (OUT gets _part<i>of<k>; cluster/generic/collect.sh
#      knockout concatenates the parts into OUT).
# Cluster wrappers: cluster/knockout_patching.sbatch (BSC), cluster/karolina/knockout_patching.sbatch.
set -euo pipefail
cd "$(dirname "$0")"

ADAPTER="${ADAPTER:-checkpoints/qwen3-vl-8b-lora-swap-detect-clevrer/checkpoint-714}"
N="${N:-999}"
OUT="${OUT:-results/knockout-patching-full/unified_knockout_patching_clevrer.csv}"
DTYPE="${DTYPE:-bfloat16}"
if [ -n "${SHARD:-}" ]; then
  OUT="${OUT%.csv}_part${SHARD%/*}of${SHARD#*/}.csv"
fi

for f in "$ADAPTER/adapter_config.json" "$ADAPTER/adapter_model.safetensors" \
         datasets/CLEVRER/scenes_finetune_heldout.json; do
  [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }
done

log="logs-knockout-patching/$(basename "$OUT" .csv)-n${N}${CHECK_ONLY:+-check}.log"
extra=()
[ -n "${SHARD:-}" ] && extra+=(--shard "$SHARD")
if [ -n "${CHECK_ONLY:-}" ]; then
  # The script opens --out for writing before the self-checks: keep that off OUT.
  OUT="$(mktemp -d)/check.csv"
  extra+=(--check-only)
elif [ -e "$OUT" ] && [ -z "${OVERWRITE:-}" ]; then
  echo "$OUT exists; set OVERWRITE=1 to replace it or pick another OUT" >&2
  exit 1
fi
# float32 makes the self-checks exact; bf16 logits need the script's default tolerance.
[ "$DTYPE" = float32 ] && extra+=(--tol 1e-3)

mkdir -p "$(dirname "$OUT")" logs-knockout-patching
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | tee "$log" || true
echo "=== $(date '+%F %T') adapter=$ADAPTER n=$N dtype=$DTYPE out=$OUT" | tee -a "$log"

python scripts/unified_knockout_patching.py \
  --adapter "$ADAPTER" --n "$N" --out "$OUT" --dtype "$DTYPE" ${extra[@]+"${extra[@]}"} 2>&1 | tee -a "$log"

if [ -z "${CHECK_ONLY:-}" ] && [ -z "${SHARD:-}" ]; then
  python plotting/summarize_knockout_patching.py "$OUT" | tee -a "$log"
fi
echo "=== $(date '+%F %T') done (log: $log)"
