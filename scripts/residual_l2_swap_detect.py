import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import csv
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


ROW_FIELDS = ["scenario", "swap_pos", "layer", "l2", "l2_relative", "cos_sim", "norm_yes", "norm_no"]


class ResidualCapture:
    """Hooks every decoder layer and records the raw (unnormed) last-token
    residual stream — the same read-out point as the logit lens, but without
    projecting it through norm + lm_head, so we can compare two runs'
    internal representations directly instead of their vocabulary readout.
    """

    def __init__(self, model):
        self._text_model = model.model.language_model
        self._captured: list[torch.Tensor] = []
        self._handles = [
            layer.register_forward_hook(self._hook) for layer in self._text_model.layers
        ]

    def _hook(self, _module, _inputs, output) -> None:
        self._captured.append(output[:, -1, :].detach().float())

    def close(self) -> None:
        for h in self._handles:
            h.remove()

    @torch.no_grad()
    def run(self, model, inputs: dict) -> list[torch.Tensor]:
        self._captured = []
        model(**inputs, use_cache=False)
        return list(self._captured)


def _compare(hidden_yes: list[torch.Tensor], hidden_no: list[torch.Tensor]) -> list[dict]:
    rows = []
    for layer_idx, (h_yes, h_no) in enumerate(zip(hidden_yes, hidden_no)):
        h_yes, h_no = h_yes[0], h_no[0]
        diff = h_yes - h_no
        norm_yes = h_yes.norm(p=2).item()
        norm_no = h_no.norm(p=2).item()
        l2 = diff.norm(p=2).item()
        cos_sim = (h_yes @ h_no / (h_yes.norm() * h_no.norm())).item()
        rows.append({
            "layer": layer_idx,
            "l2": l2,
            "l2_relative": l2 / ((norm_yes + norm_no) / 2),
            "cos_sim": cos_sim,
            "norm_yes": norm_yes,
            "norm_no": norm_no,
        })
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
    return model, processor


def encode(processor, prompt: Prompt, model_id: str, device: torch.device) -> dict:
    messages = build_messages(prompt, model_id)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return processor(text=[text], images=prompt.images, return_tensors="pt").to(device, torch.bfloat16)


def write_results(cfg: dict, rows: list[dict]) -> str:
    out_dir = cfg.get("out_dir", "outputs")
    exp_name = f"residual_l2_swap_detect_{cfg['dataset']['name']}_{cfg['model']['name']}"
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{exp_name}.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ROW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def main(cfg: dict) -> None:
    device = torch.device("cuda")
    model_id = cfg["model"]["path"]
    model, processor = load_model(model_id, device, cfg["model"].get("lora_path"))
    base = Dataset(
        cfg["dataset"]["path"],
        cfg["dataset"]["seq_len_min"],
        cfg["dataset"]["seq_len_max"],
        seed=cfg["seed"],
        manifest=cfg["dataset"].get("manifest"),
    )
    pairs = SwapDataset(base).sample_paired(cfg.get("n"))

    capture = ResidualCapture(model)
    all_rows = []

    for i, p in enumerate(pairs):
        no_prompt = Prompt(p.no_frames, cfg["system_prompt"], p.scene_description)
        hidden_no = capture.run(model, encode(processor, no_prompt, model_id, device))

        yes_prompt = Prompt(p.yes_frames, cfg["system_prompt"], p.scene_description)
        hidden_yes = capture.run(model, encode(processor, yes_prompt, model_id, device))

        layer_rows = _compare(hidden_yes, hidden_no)
        for r in layer_rows:
            r["scenario"] = p.name
            r["swap_pos"] = p.swap_pos[0]
            all_rows.append(r)

        final = layer_rows[-1]
        print(
            f"[{i + 1}/{len(pairs)}] {p.name} pos={p.swap_pos[0]}  final l2={final['l2']:.2f}  "
            f"l2_relative={final['l2_relative']:.3f}  cos_sim={final['cos_sim']:.3f}",
            flush=True,
        )

    path = write_results(cfg, all_rows)
    capture.close()
    print(f"\n=== {len(pairs)} pairs ===")
    print(f"raw: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    args = parser.parse_args()
    main(load(args.config))
