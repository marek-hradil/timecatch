"""LoRA ablation with equal-thirds layer bands, detection + localization.

Switches off parts of a trained swap-detect adapter at inference by zeroing
their lora_B weights (the adapter's output projection), so those layers behave
exactly like the base model, then re-evaluates:
  - bands are exact thirds of the LLM decoder (8B: 36 layers -> 0-11, 12-23, 24-35)
  - evaluates swap detection AND swap localization (CLEVRER held-out, or the
    three transfer datasets)
  - writes per-item CSVs (same columns as results/<model>/swap_*.csv)
  - writes adapter variants to <out_dir>/adapters; the checkpoint is not modified

Variants: full, none, only-<third>, without-<third>.

Usage (vLLM eval venv, repo root):
    python scripts/lora_ablation_thirds.py <checkpoint_dir> <out_dir> [n_layers] [clevrer|transfer] [--bands-only]
    --bands-only skips the full and none variants (already evaluated elsewhere)
"""

import csv
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))
from safetensors.torch import load_file, save_file

from dataset import Dataset, SwapDataset
from decoding import DETECT_PATTERN, swap_localize_pattern
from inference import Model, Prompt, build_messages
from full_matrix_eval import LOCALIZE_PROMPT, SWAP_PROMPT, write_rows

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
LORA_RANK = 8
BATCH_SIZE = 64
EVAL_SETS = {
    "clevrer": [
        ("clevrer-heldout", "datasets/CLEVRER", "scenes_finetune_heldout.json")
    ],
    "transfer": [
        ("craft", "datasets/CRAFT", "scenes_filtered.json"),
        ("drive-lm", "datasets/drive_lm", "scenes_filtered.json"),
        ("mtl-aqa", "datasets/MTL-AQA", "scenes_filtered.json"),
    ],
}

KEY = re.compile(r"\.layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_B\.weight$")


def thirds(n_layers: int) -> dict[str, range]:
    assert n_layers % 3 == 0, n_layers
    k = n_layers // 3
    return {f"L{i * k}-{(i + 1) * k - 1}": range(i * k, (i + 1) * k) for i in range(3)}


def variants(bands: dict[str, range]) -> dict:
    out = {"full": lambda layer, module: True, "none": None}
    for name, band in bands.items():
        out[f"only-{name}"] = lambda layer, module, band=band: layer in band
    for name, band in bands.items():
        out[f"without-{name}"] = lambda layer, module, band=band: layer not in band
    return out


def write_variant(checkpoint: Path, out_dir: Path, keep) -> None:
    """Copy the adapter with lora_B zeroed wherever keep(layer, module) is False."""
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


def run(model, scenarios, prompt, patterns, lora_path):
    answers = []
    for i in range(0, len(scenarios), BATCH_SIZE):
        batch = scenarios[i : i + BATCH_SIZE]
        prompts = [Prompt(s.frames, prompt, s.scene_description) for s in batch]
        requests = [(build_messages(p, MODEL_ID), p.images) for p in prompts]
        answers += model.ask_batch(
            requests, pattern=patterns(batch), lora_path=lora_path
        )
    return [a.strip() for a in answers]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    bands_only = "--bands-only" in sys.argv
    if len(args) < 2:
        print(
            "Usage: lora_ablation_thirds.py <checkpoint_dir> <out_dir> [n_layers] [clevrer|transfer] [--bands-only]",
            file=sys.stderr,
        )
        sys.exit(1)
    checkpoint, out_dir = Path(args[0]), Path(args[1])
    n_layers = int(args[2]) if len(args) > 2 else 36
    eval_key = args[3] if len(args) > 3 else "clevrer"
    bands = thirds(n_layers)
    print(
        f"Bands: { {k: f'{v.start}-{v.stop - 1}' for k, v in bands.items()} }",
        flush=True,
    )

    paths = {}
    for name, keep in variants(bands).items():
        if bands_only and name in ("full", "none"):
            continue
        if keep is None:
            paths[name] = None
            continue
        d = out_dir / "adapters" / name
        write_variant(checkpoint, d, keep)
        paths[name] = str(d)

    sets = []
    for tag, root, manifest in EVAL_SETS[eval_key]:
        swap = SwapDataset(
            Dataset(root, manifest=manifest, seq_len_min=4, seq_len_max=8)
        )
        sets.append((tag, swap.sample_binary(n=None), swap.sample_position(n=None)))
        print(
            f"{tag}: {len(sets[-1][1])} detect, {len(sets[-1][2])} localize", flush=True
        )

    model = Model(MODEL_ID, multi_lora=True, lora_rank=LORA_RANK)

    summary = out_dir / f"lora_ablation_thirds_{eval_key}.csv"
    with open(summary, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "task", "dataset", "accuracy", "yes_rate", "n"])
        for name, lora_path in paths.items():
            vdir = out_dir / name
            vdir.mkdir(parents=True, exist_ok=True)
            for tag, detect_sc, loc_sc in sets:
                ans = run(
                    model, detect_sc, SWAP_PROMPT, lambda b: DETECT_PATTERN, lora_path
                )
                write_rows(
                    vdir,
                    f"swap_detect_{tag}.csv",
                    [
                        [s.name, len(s.frames), s.anomaly, a]
                        for s, a in zip(detect_sc, ans)
                    ],
                )
                acc = sum(
                    a.lower() == ("yes" if s.anomaly else "no")
                    for s, a in zip(detect_sc, ans)
                ) / len(ans)
                yes = sum(a.lower() == "yes" for a in ans) / len(ans)
                w.writerow([name, "detect", tag, f"{acc:.4f}", f"{yes:.4f}", len(ans)])
                f.flush()
                print(
                    f"{name:>16}  {tag:>16}  detect    acc={acc:.3f}  yes={yes:.2f}",
                    flush=True,
                )

                ans = run(
                    model,
                    loc_sc,
                    LOCALIZE_PROMPT,
                    lambda b: [swap_localize_pattern(len(s.frames)) for s in b],
                    lora_path,
                )
                write_rows(
                    vdir,
                    f"swap_localize_{tag}.csv",
                    [
                        [s.name, len(s.frames), s.position, a]
                        for s, a in zip(loc_sc, ans)
                    ],
                )
                acc = sum(
                    a == f"{s.position[0] + 1},{s.position[1] + 1}"
                    for s, a in zip(loc_sc, ans)
                ) / len(ans)
                w.writerow([name, "localize", tag, f"{acc:.4f}", "", len(ans)])
                f.flush()
                print(f"{name:>16}  {tag:>16}  localize  acc={acc:.3f}", flush=True)
    print(f"\nWritten to {summary}")


if __name__ == "__main__":
    main()
