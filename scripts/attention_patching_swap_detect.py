"""Inter-frame attention patching for swap detection on Qwen3-VL-8B: does
the fine-tuned model's frame-to-frame attention, transplanted into the base
model, make the base model detect swaps?

Both models see the identical input. The ViT and aligner were frozen during
fine-tuning, so token positions and visual tokens are the same in both runs
and attention matrices align entry by entry. Per input:

  1. ft run (LoRA on): record every decoder layer's post-RoPE queries and keys.
  2. base run (LoRA off), patched in a band of layers: for query rows in frame
     i, the attention probabilities onto earlier frames j < i are replaced by
     the fine-tuned model's; the remaining entries of the row (own frame,
     system prompt) keep the base model's distribution, rescaled so the row
     sums to 1. Values, all weights and all other rows stay base.

Conditions: base, ft, patch_early (0-11), patch_mid (12-23), patch_late
(24-35), patch_all (0-35). A self-check (patch base with its own q/k) runs on
the first input and must reproduce the base probabilities.

The LoRA adapter is applied with forward hooks (scale alpha/r), toggled per
run, so one copy of the base weights serves both models.

Samples: balanced, one swap and one no-swap variant per scene, N_SCENES per
dataset (CLEVRER held-out, CRAFT, DriveLM, MTL-AQA), seed 42, Prompt A with
scene description (the fine-tuning format).

Writes outputs/attention_patching_swap_detect.csv.

Usage (pod):
    python scripts/attention_patching_swap_detect.py --adapter <checkpoint dir>
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import csv
import json
import re
import time

import torch
from safetensors.torch import load_file
from transformers import AttentionInterface, AutoModelForImageTextToText, AutoProcessor
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from dataset import Dataset, SwapDataset

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
SYSTEM_PROMPT = (
    "You are given a sequence of images showing a scene unfolding over time. "
    "The frames should appear in a natural temporal order, but two consecutive "
    "frames may have been swapped. Reply with only 'yes' if you detect a swap, "
    "or 'no' if the order looks correct."
)
EVAL_SETS = [
    ("clevrer-heldout", "datasets/CLEVRER", "scenes_finetune_heldout.json"),
    ("craft", "datasets/CRAFT", "scenes_filtered.json"),
    ("drive-lm", "datasets/drive_lm", "scenes_filtered.json"),
    ("mtl-aqa", "datasets/MTL-AQA", "scenes_filtered.json"),
]
N_SCENES = 50
SEED = 42
ROW_CHUNK = 512
FIELDS = ["dataset", "scenario", "n_frames", "n_tokens", "swap", "swap_pos", "condition", "p_yes", "p_no"]


class State:
    mode = "off"            # off | record | patch
    lora_on = False
    patch_layers: set[int] = set()
    frames: list[range] = []
    q: dict[int, torch.Tensor] = {}
    k: dict[int, torch.Tensor] = {}


S = State()


def repeat_kv(x: torch.Tensor, n: int) -> torch.Tensor:
    return x if n == 1 else x.repeat_interleave(n, dim=1)


def patched_rows(q_b, k_b, v, q_f, k_f, scaling, frames, out):
    """Overwrite out [1, L, H, D] rows of frames 2..n with mixed attention."""
    H = q_b.shape[1]
    k_b = repeat_kv(k_b, H // k_b.shape[1])
    k_f = repeat_kv(k_f, H // k_f.shape[1])
    v = repeat_kv(v, H // v.shape[1])
    L = q_b.shape[2]
    cols = torch.arange(L, device=q_b.device)
    for i in range(1, len(frames)):
        # Columns: tokens of earlier frames only (not text between frames).
        inter = torch.zeros(L, dtype=torch.bool, device=q_b.device)
        for f in frames[:i]:
            inter[f.start:f.stop] = True
        for r0 in range(frames[i].start, frames[i].stop, ROW_CHUNK):
            r1 = min(r0 + ROW_CHUNK, frames[i].stop)
            rows = torch.arange(r0, r1, device=q_b.device)
            causal = cols[None, :] <= rows[:, None]                      # [R, L]
            sb = (q_b[:, :, r0:r1].float() @ k_b.float().transpose(-1, -2)) * scaling
            sf = (q_f[:, :, r0:r1].float() @ k_f.float().transpose(-1, -2)) * scaling
            pb = sb.masked_fill(~causal, float("-inf")).softmax(-1)
            pf = sf.masked_fill(~causal, float("-inf")).softmax(-1)
            m = inter[None, None, None, :]
            mass_f = (pf * m).sum(-1, keepdim=True)
            rest_b = (pb * ~m).sum(-1, keepdim=True).clamp_min(1e-12)
            mixed = torch.where(m, pf, pb * (1 - mass_f) / rest_b)
            o = mixed.to(v.dtype) @ v                                     # [1, H, R, D]
            out[:, r0:r1] = o.transpose(1, 2)


def attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    out, w = sdpa_attention_forward(module, query, key, value, attention_mask,
                                    scaling=scaling, dropout=dropout, **kwargs)
    layer = getattr(module, "_patch_layer", None)
    if layer is None:
        return out, w
    if S.mode == "record":
        S.q[layer] = query.detach()
        S.k[layer] = key.detach()
    elif S.mode == "patch" and layer in S.patch_layers:
        out = out.clone()
        patched_rows(query, key, value, S.q[layer], S.k[layer],
                     scaling if scaling is not None else module.scaling, S.frames, out)
    return out, w


AttentionInterface.register("patch", attention)


def attach_lora(model, adapter_dir: str, device):
    cfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json")))
    scale = cfg["lora_alpha"] / cfg["r"]
    sd = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    key = re.compile(r"^base_model\.model\.(.+)\.lora_A\.weight$")
    modules = dict(model.named_modules())
    n = 0
    for name, a in sd.items():
        m = key.match(name)
        if not m:
            continue
        mod = modules[m.group(1)]
        A = a.to(device, torch.bfloat16)
        B = sd[name.replace("lora_A", "lora_B")].to(device, torch.bfloat16)

        def hook(_mod, inputs, output, A=A, B=B):
            if S.lora_on:
                return output + scale * ((inputs[0] @ A.T) @ B.T)
            return output

        mod.register_forward_hook(hook)
        n += 1
    print(f"LoRA: {n} modules, scale {scale}", flush=True)


def encode(processor, frames, scene_description, device):
    content = [{"type": "image"} for _ in frames]
    if scene_description:
        content.append({"type": "text", "text": scene_description})
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return processor(text=[text], images=frames, return_tensors="pt").to(device)


def frame_spans(input_ids, start_id, end_id) -> list[range]:
    ids = input_ids.tolist()
    starts = [i for i, t in enumerate(ids) if t == start_id]
    ends = [i for i, t in enumerate(ids) if t == end_id]
    assert len(starts) == len(ends) and starts
    return [range(s, e + 1) for s, e in zip(starts, ends)]


@torch.no_grad()
def run(model, inputs, yes_id, no_id) -> tuple[float, float]:
    logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1].float()
    p = logits.softmax(-1)
    return p[yes_id].item(), p[no_id].item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--n", type=int, default=N_SCENES)
    parser.add_argument("--out", default="outputs/attention_patching_swap_detect.csv")
    args = parser.parse_args()

    device = torch.device("cuda")
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, attn_implementation="patch").to(device).eval()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    layers = model.model.language_model.layers
    for i, layer in enumerate(layers):
        layer.self_attn._patch_layer = i
    n_layers = len(layers)
    third = n_layers // 3
    bands = {
        "patch_early": range(0, third),
        "patch_mid": range(third, 2 * third),
        "patch_late": range(2 * third, n_layers),
        "patch_all": range(0, n_layers),
    }
    print(f"{n_layers} layers, bands {bands}", flush=True)
    attach_lora(model, args.adapter, device)

    tok = processor.tokenizer
    yes_id = tok.encode("yes", add_special_tokens=False)[0]
    no_id = tok.encode("no", add_special_tokens=False)[0]
    start_id = tok.convert_tokens_to_ids("<|vision_start|>")
    end_id = tok.convert_tokens_to_ids("<|vision_end|>")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    t0 = time.time()
    checked = False
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for label, path, manifest in EVAL_SETS:
            pairs = SwapDataset(Dataset(path, 4, 8, seed=SEED, manifest=manifest)).sample_paired(args.n)
            for k, p in enumerate(pairs):
                for is_swap, frames in ((0, p.no_frames), (1, p.yes_frames)):
                    inputs = encode(processor, frames, p.scene_description, device)
                    S.frames = frame_spans(inputs["input_ids"][0], start_id, end_id)
                    row = {"dataset": label, "scenario": p.name, "n_frames": len(frames),
                           "n_tokens": inputs["input_ids"].shape[1], "swap": is_swap,
                           "swap_pos": p.swap_pos[0]}
                    results = {}

                    if not checked:
                        S.lora_on, S.mode = False, "record"
                        base_ref = run(model, inputs, yes_id, no_id)
                        S.mode, S.patch_layers = "patch", set(range(n_layers))
                        self_patch = run(model, inputs, yes_id, no_id)
                        print(f"self-check: base {base_ref} self-patched {self_patch}", flush=True)
                        assert abs(base_ref[0] - self_patch[0]) < 0.02 and abs(base_ref[1] - self_patch[1]) < 0.02
                        checked = True

                    S.lora_on, S.mode = True, "record"
                    results["ft"] = run(model, inputs, yes_id, no_id)
                    S.lora_on, S.mode = False, "off"
                    results["base"] = run(model, inputs, yes_id, no_id)
                    S.mode = "patch"
                    for name, band in bands.items():
                        S.patch_layers = set(band)
                        results[name] = run(model, inputs, yes_id, no_id)
                    S.mode = "off"
                    S.q.clear(); S.k.clear()

                    for cond, (py, pn) in results.items():
                        writer.writerow({**row, "condition": cond, "p_yes": f"{py:.6f}", "p_no": f"{pn:.6f}"})
                f.flush()
                print(f"[{label} {k + 1}/{len(pairs)}] {time.time() - t0:.0f}s", flush=True)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
