import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass

import torch
from PIL import Image as PILImage
from transformers import AutoModelForImageTextToText, AutoProcessor

from config import load
from dataset import Dataset, SwapDataset

# Prompt/build_messages are duplicated from inference.py rather than imported:
# the cluster's root-level scripts (swap_detect.py etc.) still run against an
# older inference.py without these, and overwriting it there would break them.


@dataclass
class Prompt:
    images: list[PILImage.Image]
    system_prompt: str
    user_text: str | None = None

    def intern_messages(self) -> list[dict]:
        text = "<image>\n" * len(self.images) + (self.user_text or "")
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": text},
        ]

    def image_messages(self) -> list[dict]:
        content = [{"type": "image", "image": img} for img in self.images]
        if self.user_text:
            content.append({"type": "text", "text": self.user_text})
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": content},
        ]


def build_messages(prompt: Prompt, model_id: str) -> list[dict]:
    if "intern" in model_id.lower():
        return prompt.intern_messages()
    return prompt.image_messages()


# Case variants a model might emit as its first response token — gathered
# rather than assumed, since unconstrained (non-regex-constrained) generation
# is free to pick any casing.
YES_STRINGS = ["yes", "Yes", " yes", " Yes", "YES"]
NO_STRINGS = ["no", "No", " no", " No", "NO"]

ROW_FIELDS = [
    "scenario",
    "ground_truth",
    "layer",
    "p_yes",
    "p_no",
    "p_yes_norm",
    "logit_yes",
    "logit_no",
]


def _single_token_ids(tokenizer, strings: list[str]) -> list[int]:
    ids = set()
    for s in strings:
        toks = tokenizer(s, add_special_tokens=False).input_ids
        if len(toks) == 1:
            ids.add(toks[0])
    return sorted(ids)


class LogitLens:
    """Hooks every decoder layer of a Qwen3-VL(-family) model. After a
    forward pass, projects each layer's last-token residual stream through
    the model's own final norm + lm_head to read off a yes/no probability
    at that depth — the standard logit-lens trick applied per layer.
    """

    def __init__(self, model, tokenizer):
        self._text_model = model.model.language_model
        self._lm_head = model.lm_head
        self.yes_ids = _single_token_ids(tokenizer, YES_STRINGS)
        self.no_ids = _single_token_ids(tokenizer, NO_STRINGS)
        self._captured: list[torch.Tensor] = []
        self._handles = [
            layer.register_forward_hook(self._hook) for layer in self._text_model.layers
        ]

    def _hook(self, _module, _inputs, output) -> None:
        # DeepStack (a few early layers) only overwrites image-token
        # positions in the *next* layer's input, so the last text-token
        # slice captured here is unaffected by it.
        self._captured.append(output[:, -1, :].detach())

    def close(self) -> None:
        for h in self._handles:
            h.remove()

    @torch.no_grad()
    def run(self, model, inputs: dict) -> list[dict]:
        self._captured = []
        model(**inputs, use_cache=False)
        rows = []
        for layer_idx, hidden in enumerate(self._captured):
            logits = self._lm_head(self._text_model.norm(hidden))[0].float()
            probs = torch.softmax(logits, dim=-1)
            p_yes = probs[self.yes_ids].sum().item()
            p_no = probs[self.no_ids].sum().item()
            rows.append(
                {
                    "layer": layer_idx,
                    "p_yes": p_yes,
                    "p_no": p_no,
                    "p_yes_norm": p_yes / (p_yes + p_no)
                    if (p_yes + p_no) > 0
                    else float("nan"),
                    "logit_yes": logits[self.yes_ids].max().item(),
                    "logit_no": logits[self.no_ids].max().item(),
                }
            )
        return rows


def load_model(model_id: str, device: torch.device, lora_path: str | None = None):
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=torch.bfloat16, trust_remote_code=True
    ).to(device)
    if lora_path is not None:
        # Merge so the hook targets (model.model.language_model.layers) stay
        # at the same attribute path as the unadapted base model.
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, lora_path).merge_and_unload()
    model.eval()
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    tokenizer = getattr(processor, "tokenizer", processor)

    return model, processor, tokenizer


def init_results(cfg: dict):
    out_dir = cfg.get("out_dir", "outputs")
    exp_name = f"logit_lens_swap_detect_{cfg['dataset']['name']}_{cfg['model']['name']}"
    os.makedirs(out_dir, exist_ok=True)
    raw_path = os.path.join(out_dir, f"{exp_name}.csv")

    return raw_path


def write_results(cfg: dict, rows: list[dict]):
    path = init_results(cfg)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ROW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n=== {cfg.get('n')} scenarios ===")
    print(f"raw:     {path}")


def main(cfg: dict) -> None:
    device = torch.device("cuda")
    model_id = cfg["model"]["path"]
    model, processor, tokenizer = load_model(model_id, device, cfg["model"].get("lora_path"))
    base = Dataset(
        cfg["dataset"]["path"],
        cfg["dataset"]["seq_len_min"],
        cfg["dataset"]["seq_len_max"],
        seed=cfg["seed"],
        manifest=cfg["dataset"].get("manifest"),
    )
    scenarios = SwapDataset(base).sample_binary(cfg.get("n"))
    include_scene_desc = cfg.get("include_scene_descriptions", True)

    lens = LogitLens(model, tokenizer)
    print(f"yes token ids: {lens.yes_ids}  no token ids: {lens.no_ids}", flush=True)

    all_rows = []

    for i, s in enumerate(scenarios):
        prompt = Prompt(
            s.frames,
            cfg["system_prompt"],
            s.scene_description if include_scene_desc else None,
        )
        messages = build_messages(prompt, model_id)
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(text=[text], images=s.frames, return_tensors="pt").to(
            device, torch.bfloat16
        )
        layer_rows = lens.run(model, inputs)
        for r in layer_rows:
            r["scenario"] = s.name
            r["ground_truth"] = s.anomaly
            all_rows.append(r)

        final = layer_rows[-1]
        print(
            f"[{i + 1}/{len(scenarios)}] {s.name}  gt={s.anomaly}  "
            f"final p_yes_norm={final['p_yes_norm']:.3f}",
            flush=True,
        )

    write_results(cfg, all_rows)
    lens.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    args = parser.parse_args()
    main(load(args.config))
