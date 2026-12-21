import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import csv
import random
from config import load
from dataset import Dataset, SwapDataset, swap_pair
from decoding import DETECT_PATTERN
from inference import Model, Prompt, build_messages
from results import Results
from sharding import apply_shard


def few_shot_examples(base: Dataset, scenarios, include_scene_desc: bool, seed: int):
    """Per query: two other scenes of the same dataset (never the query scene),
    one with a random adjacent swap ("yes") and one in order ("no"), in random
    order. Examples may be scenes that are themselves evaluated elsewhere: with
    `limit` covering a whole dataset (MTL-AQA: 338 scenes) no scene lies outside
    the evaluated set.

    Returns one zero-argument loader per query: the random draws all happen
    here, in the same order as before, but images are decoded only when a
    loader is called (per batch). Decoding every example up front ran out of
    host RAM on DriveLM (~1000 example scenes of 1600x900 frames)."""
    rng = random.Random(seed + 1)
    out = []
    for s in scenarios:
        pool = [e for e in base._index if e[0] != s.name]
        yes_entry, no_entry = rng.sample(pool, 2)
        pos = rng.randrange(len(yes_entry[1]) - 1)  # len(paths) == len(frames)
        order = [0, 1]
        rng.shuffle(order)  # same single draw as shuffling the two shots

        def load(yes_entry=yes_entry, no_entry=no_entry, pos=pos, order=order):
            yes = base._load(*yes_entry)
            no = base._load(*no_entry)
            yes_frames, _, _ = swap_pair(yes.frames, None, pos)
            shots = [
                (yes_frames, yes.scene_description if include_scene_desc else None, "yes"),
                (list(no.frames), no.scene_description if include_scene_desc else None, "no"),
            ]
            return [shots[k] for k in order]

        out.append(load)
    return out


def main(cfg: dict) -> None:
    model = Model(cfg["model"]["path"], max_images=cfg.get("max_images", 16), tensor_parallel_size=cfg["model"].get("tensor_parallel_size", 1), video_mode=cfg["model"].get("video_mode", False), max_model_len=cfg.get("max_model_len", cfg["model"].get("max_model_len")), thinking=cfg["model"].get("thinking", False), enforce_eager=cfg["model"].get("enforce_eager", False), lora_path=cfg["model"].get("lora_path"), lora_rank=cfg["model"].get("lora_rank", 16), duplicate_frames=cfg["model"].get("duplicate_frames", False), thinking_budget=cfg.get("thinking_budget", cfg["model"].get("thinking_budget")), thinking_style=cfg["model"].get("thinking_style"), mm_processor_kwargs=cfg.get("mm_processor_kwargs", cfg["model"].get("mm_processor_kwargs")), hf_overrides=cfg.get("hf_overrides", cfg["model"].get("hf_overrides")))
    model_id = cfg["model"]["path"]
    video_mode = cfg["model"].get("video_mode", False)
    base = Dataset(cfg["dataset"]["path"], cfg["dataset"]["seq_len_min"], cfg["dataset"]["seq_len_max"], seed=cfg["seed"], manifest=cfg["dataset"].get("manifest"))
    scenarios = SwapDataset(base).sample_binary(cfg.get("n"), limit=cfg.get("limit"))
    include_scene_desc = cfg.get("include_scene_descriptions", True)
    # Few-shot draws run over the whole scenario list, before sharding, so a part's
    # examples match the same rows of an unsharded run.
    examples = few_shot_examples(base, scenarios, include_scene_desc, cfg["seed"]) if cfg.get("few_shot") else None
    scenarios, part = apply_shard(scenarios, cfg.get("shard"))
    if examples is not None:
        examples, _ = apply_shard(examples, cfg.get("shard"))
    exp_name = f"swap_detect_{cfg['dataset']['name']}_{cfg['model']['name']}"
    if cfg.get("exp_suffix"):
        exp_name += f"_{cfg['exp_suffix']}"
    exp_name += part
    results = Results(exp_name, cfg["model"]["name"], total=len(scenarios), out_dir=cfg.get("out_dir", "outputs"))

    batch_size = cfg.get("batch_size", len(scenarios))
    thinking_rows = []
    for i in range(0, len(scenarios), batch_size):
        batch = scenarios[i:i + batch_size]
        prompts = [Prompt(s.frames, cfg["system_prompt"], s.scene_description if include_scene_desc else None, examples=examples[i + j]() if examples else []) for j, s in enumerate(batch)]
        requests = [(build_messages(p, model_id, video_mode, model.thinking_style), p.all_images) for p in prompts]
        answers = model.ask_batch(requests, pattern=DETECT_PATTERN)
        for s, answer in zip(batch, answers):
            results.log(s.name, len(s.frames), s.anomaly, answer)
        if model.last_thinking_stats:
            thinking_rows.extend((s.name, n, hit) for s, (n, hit) in zip(batch, model.last_thinking_stats))

    results.summary()
    if thinking_rows:
        # Reasoning length per scenario and whether the thinking budget cut it short.
        path = os.path.join(os.path.dirname(results._csv_path), "thinking.csv")
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["scenario", "reasoning_tokens", "hit_budget"])
            w.writerows(thinking_rows)
        hits = sum(hit for _, _, hit in thinking_rows)
        print(f"thinking budget {cfg.get('thinking_budget')}: {hits}/{len(thinking_rows)} hit the budget; "
              f"mean reasoning {sum(n for _, n, _ in thinking_rows) / len(thinking_rows):.0f} tokens")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--shard", help="i/k: run only part i of k (see sharding.py)")
    args = parser.parse_args()
    cfg = load(args.config)
    if args.shard:
        cfg["shard"] = args.shard
    main(cfg)
