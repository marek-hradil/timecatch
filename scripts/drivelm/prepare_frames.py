"""
Prepare DriveLM front-camera sequences in the unified dataset format.

DriveLM is not sampled from video: each scene is the native nuScenes key-frame
sequence of CAM_FRONT images, so this script only selects, orders and copies.

Reads:  datasets/drive_lm/metadata.json
        datasets/drive_lm/samples/CAM_FRONT/*.jpg  (or samples/*.jpg)
Writes: datasets/drive_lm/scenes/scene_<idx>/0.jpg, 1.jpg, ...
        datasets/drive_lm/scenes.json

Inputs are never modified. Re-running skips frames already copied.

metadata.json may be either
  - the raw DriveLM file: {scene_id: {scene_description, key_frames: {token:
    {image_paths: {CAM_FRONT: ..., ...}}}}}, or
  - the reduced file left behind by the old scripts/prepare_drivelm.py:
    {scene_id: {scene_description, frames: ["samples/<file>.jpg" | null]}}.

Scene ids are sorted so scene_<idx> is deterministic (results CSVs key on it).
Frames are sorted by the timestamp in their filename; scenes whose metadata
order differs from that are flagged with "ordering_flag": true. Frames with no
local image are dropped.

Usage:
    python3 scripts/drivelm/prepare_frames.py [--out DIR]
    # --out defaults to datasets/drive_lm
"""

import argparse
import json
import re
import shutil
from pathlib import Path

DATASET_DIR = Path(__file__).resolve().parent.parent.parent / "datasets" / "drive_lm"
SAMPLES_DIR = DATASET_DIR / "samples"

_TS_RE = re.compile(r"__(\d+)\.jpg$")


def extract_timestamp(name: str) -> int:
    m = _TS_RE.search(name)
    return int(m.group(1)) if m else 0


def find_image(filename: str) -> Path | None:
    for d in (SAMPLES_DIR / "CAM_FRONT", SAMPLES_DIR):
        p = d / filename
        if p.exists():
            return p
    return None


def cam_front_filenames(scene: dict) -> list[str]:
    """CAM_FRONT image filenames of a scene, in metadata order."""
    if "key_frames" in scene:
        paths = [kf["image_paths"].get("CAM_FRONT") for kf in scene["key_frames"].values()]
    else:
        paths = scene["frames"]
    return [Path(p).name for p in paths if p]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DATASET_DIR)
    args = ap.parse_args()
    scenes_dir = args.out / "scenes"

    metadata = json.load(open(DATASET_DIR / "metadata.json"))

    scenes, missing = [], []
    for video_index, scene_id in enumerate(sorted(metadata)):
        scene = metadata[scene_id]

        sources = []
        for name in cam_front_filenames(scene):
            src = find_image(name)
            if src is None:
                missing.append(name)
            else:
                sources.append(src)

        ordered = sorted(sources, key=lambda p: extract_timestamp(p.name))

        scene_dir = scenes_dir / f"scene_{video_index}"
        scene_dir.mkdir(parents=True, exist_ok=True)
        scene_paths = []
        for i, src in enumerate(ordered):
            dst = scene_dir / f"{i}.jpg"
            if not dst.exists():
                shutil.copy2(src, dst)
            scene_paths.append(str(dst.relative_to(args.out)))

        entry = {
            "video_index": video_index,
            "scene_paths": scene_paths,
            "scene_description": scene["scene_description"],
        }
        if ordered != sources:
            entry["ordering_flag"] = True
        scenes.append(entry)

    out_path = args.out / "scenes.json"
    with open(out_path, "w") as f:
        json.dump(scenes, f, indent=2)

    print(f"Written {len(scenes)} scenes to {out_path}")
    flagged = sum(1 for s in scenes if s.get("ordering_flag"))
    if flagged:
        print(f"  {flagged} scenes flagged with ordering issues")
    if missing:
        print(f"WARNING: {len(missing)} frames had no local image: {missing[:5]}")


if __name__ == "__main__":
    main()
