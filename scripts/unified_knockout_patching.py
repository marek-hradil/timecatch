"""Unified attention knockout and patching for swap detection on Qwen3-VL-8B
(CLEVRER held-out, fine-tuned adapter = full LoRA, checkpoint-714).

One run, one sample set, one decomposition of frame-token attention. For a
query token t in frame i, the causal attention row splits into three
disjoint column sets:

  own      tokens of frame i before t (t itself excluded)
  earlier  tokens of frames 1..i-1
  rest     everything else: t itself, system prompt, chat-template tokens

Frame span = <|vision_start|> .. <|vision_end|> of each image. Interventions
act only on rows of frame tokens, inside one band of decoder layers (thirds
of 36: early 0-11, mid 12-23, late 24-35). Text rows (scene description,
answer position) always run unmodified.

Knockout (fine-tuned model, LoRA on): attention to a column set is masked
out and the row renormalises over what is left.
  ko_within_<band>   frame tokens cannot attend to `own`
  ko_between_<band>  frame tokens cannot attend to `earlier`

Patching (zero-shot model, LoRA off, receiving the fine-tuned model's
attention for a set P of column groups). With p_s the attention probability
mass a row puts on set s and U_s = sum_{j in s} p_j v_j its weighted value
sum, the attention output is o(U_own + U_earlier + U_rest). A patched row is

    o_base( U_keep_base * (1 - sum_{s in P} m_s_ft) / sum_{s not in P} m_s_base )
  + sum_{s in P} o_ft( U_s_ft )

i.e. the fine-tuned model's share of attention on P and what it reads there
(its queries, keys, values and o_proj, all with LoRA), and the zero-shot
model's attention over the remaining sets, rescaled to fill the rest of the
row.
  patch_within_<band>   P = {own}
  patch_between_<band>  P = {earlier}
  patch_both_<band>     P = {own, earlier}   (rest = self + text stays base)

Reference conditions: base (zero-shot), ft (fine-tuned). Self-checks on the
first input: an empty knockout mask reproduces ft; patching the zero-shot
model with its own pieces, for each P on all layers, reproduces base.

Samples: first --n of the SEED-shuffled held-out scenes (natural length
distribution, 4-8 frames), each once unswapped and once with one adjacent
pair swapped (SwapDataset.sample_paired). Prompt A with scene description, the
fine-tuning format.

Writes outputs/unified_knockout_patching_clevrer.csv (same columns as the
other patching CSVs).

Usage (pod, from the repo root):
    python scripts/unified_knockout_patching.py \
        --adapter checkpoints/qwen3-vl-8b-lora-swap-detect-clevrer/v0-20261013-113923/checkpoint-714
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import csv
import random
import time

import torch
import torch.nn.functional as F
from transformers import AttentionInterface, AutoModelForImageTextToText, AutoProcessor
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from attention_patching_swap_detect import FIELDS, MODEL_ID, SEED, S, encode, frame_spans, run
from dataset import Dataset, SwapDataset
from sharding import apply_shard

DATASET = ("clevrer-heldout", "datasets/CLEVRER", "scenes_finetune_heldout.json")
N_SCENES = 200
ROW_CHUNK = 512
SETS = ("own", "earlier", "rest")
PATCH_SETS = {"within": ("own",), "between": ("earlier",), "both": ("own", "earlier")}
TOL = 0.1   # bf16 run: guards gross failure; exactness is checked in float32


class U:
    mode = "off"                          # off | knockout | record | patch
    layers: set[int] = set()
    allowed: torch.Tensor | None = None   # knockout: [L, L] bool, True = may attend
    patch: tuple[str, ...] = ()           # patch: column sets taken from ft
    rows: torch.Tensor | None = None      # [R] positions of frame tokens
    masks: dict[str, torch.Tensor] = {}   # set -> [R, L] bool
    m_ft: dict[int, dict[str, torch.Tensor]] = {}    # layer -> set -> [1, H, R, 1]
    o_ft: dict[int, dict[str, torch.Tensor]] = {}    # layer -> set -> [1, R, hidden]
    pending: dict[int, torch.Tensor] = {}            # layer -> addition at o_proj output


def build_sets(spans: list[range], L: int, device):
    rows, frame_of = [], torch.full((L,), -1, dtype=torch.long, device=device)
    for i, f in enumerate(spans):
        frame_of[f.start:f.stop] = i
        rows.extend(f)
    U.rows = torch.tensor(rows, device=device)
    cols = torch.arange(L, device=device)
    causal = cols[None, :] <= U.rows[:, None]
    fr = frame_of[U.rows][:, None]
    fc = frame_of[None, :]
    own = (fc == fr) & causal & (cols[None, :] != U.rows[:, None])
    earlier = (fc >= 0) & (fc < fr)
    U.masks = {"own": own, "earlier": earlier, "rest": causal & ~own & ~earlier}


def knockout_mask(spans: list[range], L: int, kind: str, device) -> torch.Tensor:
    """[L, L] allowed mask. Same column sets as build_sets."""
    causal = torch.ones(L, L, dtype=torch.bool, device=device).tril()
    block = torch.zeros(L, L, dtype=torch.bool, device=device)
    for i, fi in enumerate(spans):
        if kind == "within":
            block[fi.start:fi.stop, fi.start:fi.stop] = True
        elif kind == "between":
            for fj in spans[:i]:
                block[fi.start:fi.stop, fj.start:fj.stop] = True
        elif kind != "empty":
            raise ValueError(kind)
    block.fill_diagonal_(False)
    return causal & ~block


def decompose(query, key, value, scale):
    """Per column set: mass m [1, H, R, 1] and weighted value sum
    Usum [1, H, R, D] (float32) for the frame-token rows."""
    H = query.shape[1]
    k = key.repeat_interleave(H // key.shape[1], dim=1).float()
    v = value.repeat_interleave(H // value.shape[1], dim=1).float()
    R = len(U.rows)
    m = {s: torch.empty(1, H, R, 1, device=query.device) for s in SETS}
    us = {s: torch.empty(1, H, R, v.shape[-1], device=query.device) for s in SETS}
    for r0 in range(0, R, ROW_CHUNK):
        r1 = min(r0 + ROW_CHUNK, R)
        q = query[:, :, U.rows[r0:r1]].float()
        scores = (q @ k.transpose(-1, -2)) * scale
        causal = U.masks["own"][r0:r1] | U.masks["earlier"][r0:r1] | U.masks["rest"][r0:r1]
        p = scores.masked_fill(~causal[None, None], float("-inf")).softmax(-1)
        for s in SETS:
            ps = p * U.masks[s][r0:r1][None, None]
            m[s][:, :, r0:r1] = ps.sum(-1, keepdim=True)
            us[s][:, :, r0:r1] = ps @ v
    return m, us


def heads_to_hidden(x):
    """[1, H, R, D] -> [1, R, H*D]"""
    return x.transpose(1, 2).reshape(1, x.shape[2], -1)


def attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    layer = getattr(module, "_layer", None)
    scale = scaling if scaling is not None else module.scaling
    if U.mode == "knockout" and layer in U.layers:
        out = F.scaled_dot_product_attention(query, key, value, attn_mask=U.allowed[None, None],
                                             scale=scale, enable_gqa=True)
        return out.transpose(1, 2).contiguous(), None

    out, w = sdpa_attention_forward(module, query, key, value, attention_mask,
                                    scaling=scaling, dropout=dropout, **kwargs)
    if U.mode == "record" and layer is not None:
        m, us = decompose(query, key, value, scale)
        U.m_ft[layer] = {s: m[s] for s in ("own", "earlier")}
        # o_proj of the recording model (LoRA state as set by the caller).
        U.o_ft[layer] = {s: module.o_proj(heads_to_hidden(us[s]).to(out.dtype)).detach()
                         for s in ("own", "earlier")}
    elif U.mode == "patch" and layer in U.layers:
        m, us = decompose(query, key, value, scale)
        keep = [s for s in SETS if s not in U.patch]
        mass_ft = sum(U.m_ft[layer][s] for s in U.patch)
        mass_keep = sum(m[s] for s in keep).clamp_min(1e-12)
        keep_out = sum(us[s] for s in keep) * (1 - mass_ft) / mass_keep
        out = out.clone()
        out[:, U.rows] = keep_out.transpose(1, 2).to(out.dtype)
        U.pending[layer] = sum(U.o_ft[layer][s] for s in U.patch)
    return out, w


def o_proj_hook(i):
    def fn(_mod, _inputs, output):
        add = U.pending.pop(i, None)
        if add is None:
            return output
        output = output.clone()
        output[:, U.rows] += add
        return output
    return fn


AttentionInterface.register("unified", attention)


def attach_lora(model, adapter_dir: str, device, dtype):
    """attention_patching_swap_detect.attach_lora with the adapter in `dtype`
    (that one hardcodes bfloat16). Toggled by S.lora_on."""
    import json, re
    from safetensors.torch import load_file
    cfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json")))
    scale = cfg["lora_alpha"] / cfg["r"]
    sd = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    pat = re.compile(r"^base_model\.model\.(.+)\.lora_A\.weight$")
    modules = dict(model.named_modules())
    n = 0
    for name, a in sd.items():
        m = pat.match(name)
        if not m:
            continue
        A = a.to(device, dtype)
        B = sd[name.replace("lora_A", "lora_B")].to(device, dtype)

        def hook(_mod, inputs, output, A=A, B=B):
            return output + scale * ((inputs[0] @ A.T) @ B.T) if S.lora_on else output

        modules[m.group(1)].register_forward_hook(hook)
        n += 1
    print(f"LoRA: {n} modules, scale {scale}", flush=True)


def close(a, b, tol):
    return abs(a[0] - b[0]) < tol and abs(a[1] - b[1]) < tol


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--n", type=int, default=N_SCENES)
    parser.add_argument("--out", default="outputs/unified_knockout_patching_clevrer.csv")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    parser.add_argument("--tol", type=float, default=TOL,
                        help="self-check tolerance on p_yes/p_no; bf16 logits are coarse, "
                             "use ~1e-3 with --dtype float32")
    parser.add_argument("--shard", help="i/k: score only part i of k of the --n scenes (see sharding.py)")
    parser.add_argument("--check-only", action="store_true",
                        help="run the self-checks on the first input, then exit")
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, dtype=dtype, attn_implementation="unified").to(device).eval()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    layers = model.model.language_model.layers
    n_layers = len(layers)
    for i, layer in enumerate(layers):
        layer.self_attn._layer = i
        layer.self_attn.o_proj.register_forward_hook(o_proj_hook(i))
    attach_lora(model, args.adapter, device, dtype)
    third = n_layers // 3
    bands = {"early": range(0, third), "mid": range(third, 2 * third), "late": range(2 * third, n_layers)}
    print(f"{n_layers} layers, bands {bands}", flush=True)

    tok = processor.tokenizer
    yes_id = tok.encode("yes", add_special_tokens=False)[0]
    no_id = tok.encode("no", add_special_tokens=False)[0]
    start_id = tok.convert_tokens_to_ids("<|vision_start|>")
    end_id = tok.convert_tokens_to_ids("<|vision_end|>")

    label, path, manifest = DATASET
    # First --n of the SEED-shuffled held-out scenes, so the subset keeps the
    # held-out length distribution. (Dataset's stratified n-sampling caps at
    # the 2 four-frame and 9 five-frame scenes, which made earlier runs 41.)
    ds = Dataset(path, 4, 8, seed=SEED, manifest=manifest)
    index = list(ds._index)
    random.Random(SEED).shuffle(index)
    ds._index = index[:args.n]
    pairs = SwapDataset(ds).sample_paired(None)
    # Slice after the full draw, so a part's swap positions match an unsharded run.
    pairs, part = apply_shard(pairs, args.shard)
    print(f"{len(pairs)} scenes from {manifest}{' (' + part.lstrip('_') + ')' if part else ''}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    t0 = time.time()
    checked = False
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for k, p in enumerate(pairs):
            for is_swap, frames in ((0, p.no_frames), (1, p.yes_frames)):
                inputs = encode(processor, frames, p.scene_description, device)
                L = inputs["input_ids"].shape[1]
                spans = frame_spans(inputs["input_ids"][0], start_id, end_id)
                build_sets(spans, L, device)
                row = {"dataset": label, "scenario": p.name, "n_frames": len(frames),
                       "n_tokens": L, "swap": is_swap, "swap_pos": p.swap_pos[0]}
                results = {}

                # Zero-shot reference.
                S.lora_on, U.mode = False, "off"
                results["base"] = run(model, inputs, yes_id, no_id)

                if not checked:
                    # Patching: zero-shot patched with its own pieces == zero-shot.
                    U.mode = "record"
                    run(model, inputs, yes_id, no_id)
                    for pname, pset in PATCH_SETS.items():
                        U.mode, U.patch, U.layers = "patch", pset, set(range(n_layers))
                        got = run(model, inputs, yes_id, no_id)
                        print(f"self-check patch_{pname}: base {results['base']} self-patched {got}", flush=True)
                        assert close(results["base"], got, args.tol)

                # Fine-tuned reference; records ft pieces for patching.
                S.lora_on, U.mode = True, "record"
                results["ft"] = run(model, inputs, yes_id, no_id)

                if not checked:
                    # Knockout: an empty mask through the masked path == ft.
                    U.mode, U.layers = "knockout", set(range(n_layers))
                    U.allowed = knockout_mask(spans, L, "empty", device)
                    got = run(model, inputs, yes_id, no_id)
                    print(f"self-check knockout: ft {results['ft']} masked-empty {got}", flush=True)
                    assert close(results["ft"], got, args.tol)
                    checked = True
                    if args.check_only:
                        print("self-checks passed", flush=True)
                        return

                # Knockouts on the fine-tuned model.
                for kind in ("within", "between"):
                    U.mode, U.allowed = "knockout", knockout_mask(spans, L, kind, device)
                    for b, band in bands.items():
                        U.layers = set(band)
                        results[f"ko_{kind}_{b}"] = run(model, inputs, yes_id, no_id)
                U.allowed = None

                # Patches into the zero-shot model.
                S.lora_on, U.mode = False, "patch"
                for pname, pset in PATCH_SETS.items():
                    U.patch = pset
                    for b, band in bands.items():
                        U.layers = set(band)
                        results[f"patch_{pname}_{b}"] = run(model, inputs, yes_id, no_id)
                U.mode = "off"
                U.m_ft.clear(); U.o_ft.clear(); U.pending.clear()

                for cond, (py, pn) in results.items():
                    writer.writerow({**row, "condition": cond, "p_yes": f"{py:.6f}", "p_no": f"{pn:.6f}"})
            f.flush()
            print(f"[{label} {k + 1}/{len(pairs)}] {time.time() - t0:.0f}s", flush=True)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
