"""LoRA ablation: switch off parts of a trained swap-detect adapter at inference
and re-evaluate swap detection, to find which parts the fine-tuned model needs.

Parts are switched off by zeroing their lora_B weights (the adapter's output
projection), so the module behaves exactly like the base model there. Variants:
  - full / none: the whole adapter, no adapter
  - only-<band>: adapter kept in one layer band only
  - without-<band>: adapter kept everywhere except one band
  - attn-only / mlp-only: adapter kept only in q,k,v,o or only in gate,up,down

Bands (early / middle / late) come from the per-layer analyses on CLEVRER
held-out: early = fine-tuned indistinguishable from base, middle = from the
first divergence (probe jump) to where the logit lens has settled on the
answer (2B: swap/no-swap gap plateaus at ~0.9 from layer 19), late = after.

Evaluates swap detection on CLEVRER held-out and MTL-AQA with the same prompt,
scenes and swap labels as scripts/full_matrix_eval.py. Writes
<checkpoint>/lora_ablation.csv; the adapter variants go to
<checkpoint>/ablation/<variant>/.

Usage (on the cluster, vLLM eval venv):
    python scripts/lora_ablation.py <checkpoint_dir> <size>    # size: 2b or 8b
"""

import csv
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from safetensors.torch import load_file, save_file

from dataset import Dataset, SwapDataset
from decoding import DETECT_PATTERN
from inference import Model, Prompt, build_messages

SWAP_PROMPT = (
    "You are given a sequence of images showing a scene unfolding over time. "
    "The frames should appear in a natural temporal order, but two consecutive "
    "frames may have been swapped. Reply with only 'yes' if you detect a swap, "
    "or 'no' if the order looks correct."
)

BATCH_SIZE = 64
LORA_RANK = 8

MODELS = {
    "2b": {
        "model_id": "Qwen/Qwen3-VL-2B-Instruct",
        "bands": {"early": range(0, 14), "middle": range(14, 20), "late": range(20, 28)},
    },
    "8b": {
        "model_id": "Qwen/Qwen3-VL-8B-Instruct",
        "bands": {"early": range(0, 14), "middle": range(14, 26), "late": range(26, 36)},
    },
}
ATTN = {"q_proj", "k_proj", "v_proj", "o_proj"}
MLP = {"gate_proj", "up_proj", "down_proj"}

EVAL_SETS = [
    ("clevrer-heldout", "datasets/CLEVRER", "scenes_finetune_heldout.json"),
    ("mtl-aqa", "datasets/MTL-AQA", "scenes_filtered.json"),
]

KEY = re.compile(r"\.layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_B\.weight$")


def variants(bands: dict[str, range]) -> dict:
    """variant name -> predicate(layer, module) saying whether the adapter stays on.
    None means no adapter at all."""
    out = {"full": lambda layer, module: True, "none": None}
    for name, band in bands.items():
        out[f"only-{name}"] = lambda layer, module, band=band: layer in band
        out[f"without-{name}"] = lambda layer, module, band=band: layer not in band
    out["attn-only"] = lambda layer, module: module in ATTN
    out["mlp-only"] = lambda layer, module: module in MLP
    return out


def write_variant(checkpoint: Path, out_dir: Path, keep) -> None:
    weights = load_file(str(checkpoint / "adapter_model.safetensors"))
    n_zeroed = 0
    for key, tensor in weights.items():
        m = KEY.search(key)
        if m and not keep(int(m.group(1)), m.group(2)):
            weights[key] = tensor.zero_()
            n_zeroed += 1
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(weights, str(out_dir / "adapter_model.safetensors"))
    shutil.copy(checkpoint / "adapter_config.json", out_dir / "adapter_config.json")
    print(f"  {out_dir.name}: zeroed {n_zeroed} lora_B matrices", flush=True)


def evaluate(model: Model, model_id: str, scenarios, lora_path: str | None) -> tuple[float, float]:
    n_correct = n_yes = 0
    for i in range(0, len(scenarios), BATCH_SIZE):
        batch = scenarios[i:i + BATCH_SIZE]
        prompts = [Prompt(s.frames, SWAP_PROMPT, s.scene_description) for s in batch]
        requests = [(build_messages(p, model_id), p.images) for p in prompts]
        answers = model.ask_batch(requests, pattern=DETECT_PATTERN, lora_path=lora_path)
        for s, answer in zip(batch, answers):
            answer = answer.strip().lower()
            n_correct += answer == ("yes" if s.anomaly else "no")
            n_yes += answer == "yes"
    return n_correct / len(scenarios), n_yes / len(scenarios)


def main():
    if len(sys.argv) != 3 or sys.argv[2] not in MODELS:
        print("Usage: lora_ablation.py <checkpoint_dir> <2b|8b>", file=sys.stderr)
        sys.exit(1)
    checkpoint = Path(sys.argv[1])
    spec = MODELS[sys.argv[2]]
    model_id = spec["model_id"]

    print(f"Bands: { {k: f'{v.start}-{v.stop - 1}' for k, v in spec['bands'].items()} }")
    paths: dict[str, str | None] = {}
    for name, keep in variants(spec["bands"]).items():
        if keep is None:
            paths[name] = None
            continue
        out_dir = checkpoint / "ablation" / name
        write_variant(checkpoint, out_dir, keep)
        paths[name] = str(out_dir)

    eval_sets = []
    for label, root, manifest in EVAL_SETS:
        scenarios = SwapDataset(Dataset(root, manifest=manifest)).sample_binary(n=None)
        eval_sets.append((label, scenarios))
        print(f"{label}: {len(scenarios)} scenarios")

    model = Model(model_id, multi_lora=True, lora_rank=LORA_RANK)

    out_path = checkpoint / "lora_ablation.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["variant", "dataset", "accuracy", "yes_rate", "n"])
        for name, lora_path in paths.items():
            for label, scenarios in eval_sets:
                acc, yes = evaluate(model, model_id, scenarios, lora_path)
                print(f"{name:>16}  {label:>16}  acc={acc:.3f}  yes={yes:.2f}", flush=True)
                writer.writerow([name, label, f"{acc:.4f}", f"{yes:.4f}", len(scenarios)])
                f.flush()
    print(f"\nWritten to {out_path}")


if __name__ == "__main__":
    main()
