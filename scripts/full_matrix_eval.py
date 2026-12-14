"""Consolidated full-matrix evaluation for one fine-tuned (swap-detect-only)
checkpoint: (1) own held-out swap-detect, (2) own held-out swap-localize
(a task never trained on), (3) swap-detect transfer to the other three full
datasets. Loads the model once with a single fixed adapter — no need for
multi_lora here since we're only evaluating one checkpoint, unlike
checkpoint_sweep.py which sweeps many.

Consolidating into one job avoids ~4 separate cluster submissions per
trained model, each of which reloads the 2B base model from scratch and is
independently subject to SLURM queue waits (seen up to 25-30 min each
during this project).

Writes per-item CSVs (swap_{detect,localize}_<dataset>.csv, same columns as
results/<model>/) and the aggregate full_matrix_eval_<home>.csv into out_dir.
Localization runs on every dataset, not only the home one. Pass "none" as
lora_path to evaluate the zero-shot base model on the same items.

Usage (vLLM eval venv):
    python3 scripts/full_matrix_eval.py <lora_path|none> <home_dataset_key> <out_dir> [heldout_manifest]
    # home_dataset_key one of: clevrer, craft, drive-lm, mtl-aqa
    # heldout_manifest defaults to scenes_finetune_heldout.json; override for
    # variant runs (e.g. mtl-aqa-full80's fresh scenes_finetune_heldout_full80.json)
"""

import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from dataset import Dataset, SwapDataset
from decoding import DETECT_PATTERN, swap_localize_pattern
from inference import Model, Prompt, build_messages

# Base model the adapter was trained on; override via the environment for
# other scales (e.g. MODEL_ID=Qwen/Qwen3-VL-8B-Instruct).
MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen3-VL-2B-Instruct")

SWAP_PROMPT = (
    "You are given a sequence of images showing a scene unfolding over time. "
    "The frames should appear in a natural temporal order, but two consecutive "
    "frames may have been swapped. Reply with only 'yes' if you detect a swap, "
    "or 'no' if the order looks correct."
)
LOCALIZE_PROMPT = (
    "You are given a sequence of images showing a scene unfolding over time. "
    "Exactly two consecutive frames have been swapped. Reply with only the two "
    "frame numbers that are out of order, separated by a comma. For example: "
    "3,4 means frames 3 and 4 were swapped. Use 1-based indexing (1 for the "
    "first frame)."
)

BATCH_SIZE = 64
LORA_RANK = 8
SEQ_LEN_MIN = 4
SEQ_LEN_MAX = 8

# root: dataset directory. full_manifest: complete dataset (for transfer
# eval into datasets this checkpoint was never trained on at all).
# heldout_manifest: the 20% split disjoint from this dataset's own training
# data (only meaningful for the home dataset).
DATASETS = {
    "clevrer": {"root": "datasets/CLEVRER", "full_manifest": "scenes_filtered.json"},
    "craft": {"root": "datasets/CRAFT", "full_manifest": "scenes_filtered.json"},
    "drive-lm": {"root": "datasets/drive_lm", "full_manifest": "scenes_filtered.json"},
    "mtl-aqa": {"root": "datasets/MTL-AQA", "full_manifest": "scenes_filtered.json"},
}
HELDOUT_MANIFEST = "scenes_finetune_heldout.json"


def _log(rows, s, ground_truth, answer):
    rows.append([s.name, len(s.frames), ground_truth, answer.strip()])


def write_rows(out_dir: Path, name: str, rows: list) -> None:
    """Per-item CSV in the same format as results/<model>/swap_*.csv."""
    with open(out_dir / name, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scenario", "seq_len", "ground_truth", "answer"])
        writer.writerows(rows)


def evaluate_detect(model: Model, scenarios, rows: list) -> tuple[float, float, int]:
    n_correct = 0
    n_yes = 0
    for i in range(0, len(scenarios), BATCH_SIZE):
        batch = scenarios[i:i + BATCH_SIZE]
        prompts = [Prompt(s.frames, SWAP_PROMPT, s.scene_description) for s in batch]
        requests = [(build_messages(p, MODEL_ID), p.images) for p in prompts]
        answers = model.ask_batch(requests, pattern=DETECT_PATTERN)
        for s, answer in zip(batch, answers):
            _log(rows, s, s.anomaly, answer)
            expected = "yes" if s.anomaly else "no"
            answer = answer.strip().lower()
            if answer == expected:
                n_correct += 1
            if answer == "yes":
                n_yes += 1
    n = len(scenarios)
    return n_correct / n, n_yes / n, n


def evaluate_localize(model: Model, scenarios, rows: list) -> tuple[float, int]:
    n_correct = 0
    for i in range(0, len(scenarios), BATCH_SIZE):
        batch = scenarios[i:i + BATCH_SIZE]
        prompts = [Prompt(s.frames, LOCALIZE_PROMPT, s.scene_description) for s in batch]
        requests = [(build_messages(p, MODEL_ID), p.images) for p in prompts]
        answers = model.ask_batch(requests, pattern=[swap_localize_pattern(len(s.frames)) for s in batch])
        for s, answer in zip(batch, answers):
            _log(rows, s, s.position, answer)
            i0, j0 = s.position
            expected = f"{i0 + 1},{j0 + 1}"
            if answer.strip() == expected:
                n_correct += 1
    n = len(scenarios)
    return n_correct / n, n


def main():
    if len(sys.argv) not in (4, 5):
        print("Usage: full_matrix_eval.py <lora_path|none> <home_dataset_key> <out_dir> [heldout_manifest]",
              file=sys.stderr)
        sys.exit(1)
    lora_path = None if sys.argv[1].lower() == "none" else sys.argv[1]
    home_key = sys.argv[2]
    out_dir = Path(sys.argv[3])
    heldout_manifest = sys.argv[4] if len(sys.argv) > 4 else HELDOUT_MANIFEST
    if home_key not in DATASETS:
        print(f"Unknown dataset key {home_key!r}, expected one of {list(DATASETS)}", file=sys.stderr)
        sys.exit(1)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = Model(MODEL_ID, lora_path=lora_path, lora_rank=LORA_RANK)

    results = []
    for key, cfg in DATASETS.items():
        # home dataset: its held-out split; the others: full dataset (transfer)
        is_home = key == home_key
        manifest = heldout_manifest if is_home else cfg["full_manifest"]
        tag = f"{key}-heldout" if is_home else key
        kind = "own_heldout" if is_home else "transfer"
        dataset = Dataset(cfg["root"], manifest=manifest, seq_len_min=SEQ_LEN_MIN, seq_len_max=SEQ_LEN_MAX)
        swap_data = SwapDataset(dataset)

        rows: list = []
        acc, yes_rate, n = evaluate_detect(model, swap_data.sample_binary(n=None), rows)
        write_rows(out_dir, f"swap_detect_{tag}.csv", rows)
        print(f"[{home_key}] {kind} swap-detect -> {tag}: {acc:.3f} (yes={yes_rate:.2f}, n={n})", flush=True)
        results.append([f"{kind}_detect", tag, f"{acc:.4f}", f"{yes_rate:.4f}", n])

        rows = []
        loc_acc, n_loc = evaluate_localize(model, swap_data.sample_position(n=None), rows)
        write_rows(out_dir, f"swap_localize_{tag}.csv", rows)
        print(f"[{home_key}] {kind} swap-localize -> {tag}: {loc_acc:.3f} (n={n_loc})", flush=True)
        results.append([f"{kind}_localize", tag, f"{loc_acc:.4f}", "", n_loc])

    out_path = out_dir / f"full_matrix_eval_{home_key}.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["eval", "dataset", "accuracy", "yes_rate", "n"])
        writer.writerows(results)
    print(f"\nWritten to {out_path}")


if __name__ == "__main__":
    main()
