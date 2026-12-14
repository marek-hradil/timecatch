import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
from config import load
from dataset import Dataset, CorruptDataset, donor_pools_from_config, system_prompt_for
from decoding import corrupt_localize_pattern
from inference import Model, Prompt, build_messages
from results import Results
from sharding import apply_shard


def main(cfg: dict) -> None:
    run(cfg, Model.from_config(cfg["model"]))


def run(cfg: dict, model: Model) -> None:
    model_id = cfg["model"]["path"]
    video_mode = cfg["model"].get("video_mode", False)
    base = Dataset(cfg["dataset"]["path"], cfg["dataset"]["seq_len_min"], cfg["dataset"]["seq_len_max"], seed=cfg["seed"], manifest=cfg["dataset"].get("manifest"))
    scenarios = CorruptDataset(base, corruption=cfg.get("corruption", "flip"), grid=cfg.get("grid", 4), donor_pools=donor_pools_from_config(cfg)).sample_position(cfg.get("n"), limit=cfg.get("limit"))
    scenarios, part = apply_shard(scenarios, cfg.get("shard"))  # after the full draw: rows match an unsharded run
    exp_name = f"corrupt_localize_{cfg['dataset']['name']}_{cfg['model']['name']}{part}"
    results = Results(exp_name, cfg["model"]["name"], total=len(scenarios), out_dir=cfg.get("out_dir", "outputs"))

    include_scene_desc = cfg.get("include_scene_descriptions", True)
    batch_size = cfg.get("batch_size", len(scenarios))
    for i in range(0, len(scenarios), batch_size):
        batch = scenarios[i:i + batch_size]
        prompts = [Prompt(s.frames, system_prompt_for(cfg, s), s.scene_description if include_scene_desc else None) for s in batch]
        requests = [(build_messages(p, model_id, video_mode), p.images) for p in prompts]
        answers = model.ask_batch(requests, pattern=[corrupt_localize_pattern(len(s.frames)) for s in batch])
        for s, answer in zip(batch, answers):
            results.log(s.name, len(s.frames), s.position[0], answer)

    results.summary()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--shard", help="i/k: run only part i of k (see sharding.py)")
    args = parser.parse_args()
    cfg = load(args.config)
    if args.shard:
        cfg["shard"] = args.shard
    main(cfg)
