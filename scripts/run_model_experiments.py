"""Run several experiment configs for ONE model in a single process, loading the
model once instead of once per config.

Configs are listed one per line in a text file (blank lines and # comments are
ignored). All of them must use the same model. Each config runs through the
run(cfg, model) of the script it names; a failing config is reported and the
rest still run (exit code is non-zero if any failed).

Usage:
    python scripts/run_model_experiments.py <configs.txt> [--out-root DIR]

--out-root prefixes every config's out_dir (outputs/, outputs-no-scene-desc/, ...),
keeping a rerun's outputs apart from earlier ones.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import importlib.util
import traceback

from config import load
from inference import Model

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_script(name: str):
    # Load by file path: a plain `import swap_localize` can resolve to a stale
    # same-named copy in the repo root (it is first on sys.path).
    spec = importlib.util.spec_from_file_location(f"scripts.{name}", os.path.join(SCRIPTS_DIR, f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# cfg["script"] basename → module exposing run(cfg, model)
RUNNERS = {name: _load_script(name) for name in ("swap_localize", "corrupt_localize", "human_swap_localize")}


def read_config_list(path: str) -> list[str]:
    with open(path) as f:
        lines = [line.split("#", 1)[0].strip() for line in f]
    return [line for line in lines if line]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config_list")
    parser.add_argument("--out-root", default=None)
    args = parser.parse_args()

    paths = read_config_list(args.config_list)
    cfgs = [load(p) for p in paths]
    if not cfgs:
        sys.exit(f"No configs in {args.config_list}")
    models = {cfg["model"]["name"] for cfg in cfgs}
    if len(models) != 1 or any(cfg["model"] != cfgs[0]["model"] for cfg in cfgs):
        sys.exit(f"All configs must use the same model, got {sorted(models)}")
    unknown = {os.path.basename(cfg["script"]) for cfg in cfgs} - RUNNERS.keys()
    if unknown:
        sys.exit(f"No runner for scripts {sorted(unknown)}")

    model = Model.from_config(cfgs[0]["model"])

    failed = []
    for i, (path, cfg) in enumerate(zip(paths, cfgs), 1):
        print(f"\n##### [{i}/{len(cfgs)}] {path}", flush=True)
        if args.out_root:
            cfg["out_dir"] = os.path.join(args.out_root, cfg.get("out_dir", "outputs"))
        try:
            RUNNERS[os.path.basename(cfg["script"])].run(cfg, model)
        except Exception:
            traceback.print_exc()
            failed.append(path)

    print(f"\n##### done: {len(cfgs) - len(failed)}/{len(cfgs)} succeeded", flush=True)
    for path in failed:
        print(f"FAILED: {path}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
