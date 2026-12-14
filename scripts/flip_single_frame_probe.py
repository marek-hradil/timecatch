"""Single-frame control for the flip corruption.

For every corrupt-localize scenario (same seed/sampling as the flip runs), show the
model ONLY the flipped frame, and separately ONLY its upright original, and ask
whether the image is upside down. This measures whether the model can perceive the
flip at all, independent of the rest of the sequence.

Several prompt / resolution variants can be run against one model load:

  python scripts/flip_single_frame_probe.py <model.yaml> <out.csv> [--n 100]
      [--datasets craft ...]
      [--variant NAME PROMPT_KEY UPSCALE PREPROC [SHOTS]]...   # e.g. --variant basket_3x basket 3 none
      [--demos config/flip_probe_demos.json]          # few-shot demo frames per dataset (held-out scenes)
                                                       # UPSCALE: integer factor, or sN = short side >= N px

PROMPT_KEY is one of the keys in PROMPTS. PREPROC is "none" or "red_basket"
(CRAFT only: recolour the light-gray basket fill to red, applied to the upright
frame before flipping). With no --variant, runs the neutral prompt at native
resolution with no preprocessing.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import csv
import json
import numpy as np
import yaml
from PIL import Image as PILImage
from scipy import ndimage
from dataset import Dataset, CorruptDataset
from decoding import DETECT_PATTERN
from inference import Model, Prompt, build_messages

_ANSWER = "Reply with only 'yes' if the image is upside down, or 'no' if it is upright."
PROMPTS = {
    "neutral": f"You are given a single image. {_ANSWER}",
    "basket": (
        "You are given a single image from a 2D physics simulation. When the image is upright, "
        "a gray basket sits at the bottom of the image and objects fall downward under gravity "
        f"toward it. {_ANSWER}"
    ),
    "red_basket": (
        "You are given a single image from a 2D physics simulation. When the image is upright, "
        "a red basket sits at the bottom of the image and objects fall downward under gravity "
        f"toward it. {_ANSWER}"
    ),
    "scrambled": (
        "You are given a single image. Reply with only 'yes' if the image has been scrambled "
        "(cut into tiles that were rearranged), or 'no' if it is an intact image."
    ),
    "gravity": (
        "You are given a single image. In an upright image, gravity points down: the ground, floor "
        "or water is at the bottom, objects rest on surfaces or fall downward, and any text reads "
        f"normally. {_ANSWER}"
    ),
    "repeated": (
        "You are given a single image. Reply with only 'yes' if the image shows the same scene "
        "repeated several times (identical copies tiled in a grid), or 'no' if it shows a single scene."
    ),
    "cup": (
        "You are given a single image from a 2D physics simulation. When the image is upright, "
        "the light gray cup sits at the bottom of the image with its open side facing up, and "
        f"objects fall downward under gravity into it. {_ANSWER}"
    ),
}
DATASETS = ["clevrer", "craft", "drive-lm", "mtl-aqa"]


def craft_basket_mask(img: PILImage.Image) -> np.ndarray | None:
    """Largest light-gray blob in the bottom rows = the CRAFT basket fill (~860 px at 256x256)."""
    a = np.asarray(img.convert("RGB")).astype(int)
    mx, mn = a.max(2), a.min(2)
    g = (mn >= 212) & (mx <= 238) & ((mx - mn) < 8)
    g[:200] = False
    lab, k = ndimage.label(g)
    if k == 0:
        return None
    sizes = ndimage.sum(g, lab, range(1, k + 1))
    m = lab == int(np.argmax(sizes)) + 1
    return m if m.sum() >= 300 else None


def red_basket(img: PILImage.Image) -> tuple[PILImage.Image, bool]:
    m = craft_basket_mask(img)
    if m is None:
        return img, False
    a = np.asarray(img.convert("RGB")).copy()
    a[m] = (220, 30, 30)
    return PILImage.fromarray(a), True


def upscale(img: PILImage.Image, factor: int | str) -> PILImage.Image:
    """factor: an integer multiplier, or "sN" = scale up so the short side is at least N px
    (never downscales)."""
    if isinstance(factor, str) and factor.startswith("s"):
        f = int(factor[1:]) / min(img.size)
        if f <= 1:
            return img
        return img.resize((round(img.width * f), round(img.height * f)), PILImage.Resampling.LANCZOS)
    if int(factor) == 1:
        return img
    return img.resize((img.width * int(factor), img.height * int(factor)), PILImage.Resampling.LANCZOS)


def load_demos(path: str | None, key: str, shots: int, factor, corruption_ds) -> list:
    """Few-shot examples: shots//2 upright ('no') + shots//2 flipped ('yes') demo frames from
    held-out scenes, kept in the file's (shuffled) order. Same upscaling as the query."""
    if shots == 0:
        return []
    assert path, "--demos is required when SHOTS > 0"
    picks = json.load(open(path))[key]
    ups = [d for d in picks if not d["flipped"]][: shots // 2]
    flips = [d for d in picks if d["flipped"]][: shots // 2]
    chosen = [d for d in picks if d in ups or d in flips]
    out = []
    for d in chosen:
        img = PILImage.open(d["path"]).convert("RGB")
        if d["flipped"]:
            img = corruption_ds.corrupt_frame(img, d["scene"], -1)
        out.append(([upscale(img, factor)], None, "yes" if d["flipped"] else "no"))
    return out


def main(model_yaml: str, out_csv: str, n: int, datasets: list[str], variants: list[tuple], corruption: str = "flip", demos: str | None = None) -> None:
    model_cfg = yaml.safe_load(open(model_yaml))
    model = Model.from_config(model_cfg)

    frames = []  # (dataset, scenario, seq_len, position, clean image, CorruptDataset)
    for key in datasets:
        dcfg = yaml.safe_load(open(f"config/datasets/{key}.yaml"))
        base = Dataset(dcfg["path"], dcfg["seq_len_min"], dcfg["seq_len_max"], seed=42, manifest=dcfg.get("manifest"))
        cd = CorruptDataset(base, corruption=corruption)
        corrupted = cd.sample_position(n)
        clean = base.sample(n)  # same RNG stream -> same scenes, same order
        for s, c in zip(corrupted, clean):
            assert s.name == c.name
            i = s.position[0]
            frames.append((key, s.name, len(s.frames), i, c.frames[i], cd))

    rows, requests = [], []
    for name, prompt_key, factor, preproc, shots in variants:
        demo_cache = {}
        for key, scen, n_frames, i, clean_img, cd in frames:
            if key not in demo_cache:
                demo_cache[key] = load_demos(demos, key, shots, factor, cd)
            found = ""
            if preproc == "red_basket":
                clean_img, ok = red_basket(clean_img)
                found = int(ok)
            bad_img = cd.corrupt_frame(clean_img, scen, i)  # identical to the sequence runs
            for cond, img in (("corrupted", bad_img), ("clean", clean_img)):
                p = Prompt([upscale(img, factor)], PROMPTS[prompt_key], examples=demo_cache[key])
                requests.append((build_messages(p, model_cfg["path"]), p.all_images))
                rows.append((name, prompt_key, factor, preproc, shots, found, key, scen, n_frames, i, cond))
    answers = model.ask_batch(requests, pattern=DETECT_PATTERN)

    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "prompt", "upscale", "preproc", "shots", "basket_found", "dataset", "scenario", "seq_len", "position", "condition", "answer"])
        for row, a in zip(rows, answers):
            w.writerow([*row, a.strip()])
    print(f"wrote {len(rows)} rows to {out_csv}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model_yaml")
    ap.add_argument("out_csv")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--corruption", default="flip", choices=["flip", "shuffle", "selftile"])
    ap.add_argument("--variant", nargs="+", action="append", metavar="FIELD",
                    help="NAME PROMPT_KEY UPSCALE PREPROC [SHOTS]")
    ap.add_argument("--demos", default=None)
    a = ap.parse_args()
    raw = a.variant or [["neutral_1x", "neutral", "1", "none"]]
    for v in raw:
        assert len(v) in (4, 5), f"--variant needs NAME PROMPT_KEY UPSCALE PREPROC [SHOTS], got {v}"
    variants = [(v[0], v[1], v[2] if v[2].startswith("s") else int(v[2]), v[3], int(v[4]) if len(v) == 5 else 0) for v in raw]
    for _, k, _, pre, _ in variants:
        assert k in PROMPTS, f"unknown prompt key {k!r}; choose from {list(PROMPTS)}"
        assert pre in ("none", "red_basket"), f"unknown preproc {pre!r}"
    main(a.model_yaml, a.out_csv, a.n, a.datasets, variants, a.corruption, a.demos)
