"""Accuracies of tab:finetuning (Qwen3-VL-8B LoRA, adapter kept or zeroed per
third of the decoder), printed as plain text.

Sources:
  zero-shot row    results/qwen3-vl-8b/swap_{detect,localize}_<dataset>.csv
                   (main-table runs; CLEVRER here is the full set, not held-out)
  E+M+L row        results/finetune-eval-8b/qwen3-vl-8b-ft/full_matrix_eval_clevrer.csv
                   (scripts/full_matrix_eval.py)
  band rows        results/lora-thirds-8b/lora_ablation_thirds{,_transfer}.csv
                   (scripts/lora_ablation_thirds.py)

Usage: python plotting/print_finetune_thirds_table.py
"""

import csv
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
DATASETS = ["clevrer-heldout", "craft", "drive-lm", "mtl-aqa"]
ZS_NAME = {"clevrer-heldout": "clevrer"}

# (E, M, L) -> lora_ablation_thirds variant
ROWS = [
    ((1, 0, 0), "only-L0-11"),
    ((0, 1, 0), "only-L12-23"),
    ((0, 0, 1), "only-L24-35"),
    ((1, 1, 0), "without-L24-35"),
    ((0, 1, 1), "without-L0-11"),
    ((1, 0, 1), "without-L12-23"),
]


def fmt(x: float) -> str:
    # round half up on the stored 4-decimal accuracy (0.5415 -> 54.2)
    return str(Decimal(f"{100 * x:.2f}").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def _pair(s: str) -> tuple[int, int] | None:
    nums = re.findall(r"\d+", s)
    return (int(nums[0]), int(nums[1])) if len(nums) >= 2 else None


def _correct(task: str, gt: str, ans: str) -> bool:
    # same scoring as plotting/print_video_subset_table.py: detect gt is
    # True/False; localize gt is the 0-based pair, the answer 1-based
    if task == "detect":
        return (gt.strip() == "True") == (ans.strip().lower() == "yes")
    g, a = _pair(gt), _pair(ans)
    return g is not None and a is not None and sorted(a) == [g[0] + 1, g[1] + 1]


def zero_shot(task: str, ds: str) -> float:
    with open(RES / "qwen3-vl-8b" / f"swap_{task}_{ZS_NAME.get(ds, ds)}.csv") as f:
        rows = list(csv.DictReader(f))
    return sum(_correct(task, r["ground_truth"], r["answer"]) for r in rows) / len(rows)


def thirds() -> dict:
    out = {}
    for name in ("lora_ablation_thirds.csv", "lora_ablation_thirds_transfer.csv"):
        with open(RES / "lora-thirds-8b" / name) as f:
            for r in csv.DictReader(f):
                out[(r["variant"], r["task"], r["dataset"])] = float(r["accuracy"])
    return out


def full_adapter() -> dict:
    out = {}
    with open(RES / "finetune-eval-8b" / "qwen3-vl-8b-ft" / "full_matrix_eval_clevrer.csv") as f:
        for r in csv.DictReader(f):
            task = "detect" if r["eval"].endswith("detect") else "localize"
            out[(task, r["dataset"])] = float(r["accuracy"])
    return out


def main() -> None:
    t, full = thirds(), full_adapter()
    head = "E M L | " + " ".join(f"{d[:7]:>7}" for d in DATASETS) + " | " + " ".join(f"{d[:7]:>7}" for d in DATASETS)
    print(f"{'':6}  {'Temporal Detect':^31}   {'Temporal Localize':^31}")
    print(head)
    print("-" * len(head))
    zs = [zero_shot(k, d) for k in ("detect", "localize") for d in DATASETS]
    print("0 0 0 | " + " ".join(f"{fmt(v):>7}" for v in zs[:4]) + " | " + " ".join(f"{fmt(v):>7}" for v in zs[4:]))
    for (e, m, l), variant in ROWS:
        vals = [t[(variant, k, d)] for k in ("detect", "localize") for d in DATASETS]
        print(f"{e} {m} {l} | " + " ".join(f"{fmt(v):>7}" for v in vals[:4]) + " | " + " ".join(f"{fmt(v):>7}" for v in vals[4:]))
    vals = [full[(k, d)] for k in ("detect", "localize") for d in DATASETS]
    print("1 1 1 | " + " ".join(f"{fmt(v):>7}" for v in vals[:4]) + " | " + " ".join(f"{fmt(v):>7}" for v in vals[4:]))


if __name__ == "__main__":
    main()
