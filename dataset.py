import json
import os
import random
import numpy as np
import zlib
from dataclasses import dataclass
from pathlib import Path
from PIL import Image as PILImage


@dataclass
class Scenario:
    name: str
    frames: list[PILImage.Image]
    scene_description: str | None = None
    paths: list[str] | None = None


@dataclass
class BinaryScenario:
    name: str
    frames: list[PILImage.Image]
    anomaly: bool
    scene_description: str | None = None
    paths: list[str] | None = None
    donor: str | None = None  # corruption="foreign": donor dataset named in the prompt


@dataclass
class PositionScenario:
    name: str
    frames: list[PILImage.Image]
    position: tuple[int, int]
    scene_description: str | None = None
    donor: str | None = None  # corruption="foreign": donor dataset named in the prompt


@dataclass
class PairedScenario:
    """Both variants of one scene — unmodified and with one adjacent pair
    swapped — sharing everything else, for probes that compare a model's
    internal state on matched yes/no inputs of the same underlying scene.
    """

    name: str
    no_frames: list[PILImage.Image]
    yes_frames: list[PILImage.Image]
    swap_pos: tuple[int, int]
    scene_description: str | None = None


# Internal index entry: (name, frame_paths, scene_description)
_Entry = tuple[str, list[str], str | None]


class Dataset:
    def __init__(
        self,
        path: str,
        seq_len_min: int = 4,
        seq_len_max: int = 8,
        seed: int = 42,
        manifest: str | None = None,
    ):
        self.seed = seed
        root = Path(path)
        self._index: list[_Entry] = (
            self._load_manifest(root, manifest, seq_len_min, seq_len_max)
            if manifest
            else self._scan_dirs(root, seq_len_min, seq_len_max)
        )

    @staticmethod
    def _load_manifest(root: Path, manifest: str, seq_len_min: int, seq_len_max: int) -> list[_Entry]:
        with open(root / manifest) as f:
            entries = json.load(f)
        index = []
        for entry in entries:
            paths = [str(root / p) for p in entry["scene_paths"]]
            if seq_len_min <= len(paths) <= seq_len_max:
                name = Path(entry["scene_paths"][0]).parent.name
                index.append((name, paths, entry.get("scene_description")))
        return index

    @staticmethod
    def _scan_dirs(root: Path, seq_len_min: int, seq_len_max: int) -> list[_Entry]:
        index = []
        for name in sorted(os.listdir(root)):
            d = root / name
            if not d.is_dir():
                continue
            paths = Dataset._frame_paths(d)
            if seq_len_min <= len(paths) <= seq_len_max:
                index.append((name, paths, None))
        return index

    @staticmethod
    def _frame_paths(d: Path) -> list[str]:
        exts = {".png", ".jpg", ".jpeg"}
        paths = [
            str(d / name)
            for name in os.listdir(d)
            if not name.startswith(".") and Path(name).suffix.lower() in exts
        ]
        paths.sort(key=lambda p: int(Path(p).stem))
        return paths

    def _group_by_length(self) -> dict[int, list[_Entry]]:
        groups: dict[int, list[_Entry]] = {}
        for entry in self._index:
            groups.setdefault(len(entry[1]), []).append(entry)
        return groups

    def _select(self, n: int | None, rng: random.Random) -> list[_Entry]:
        if n is None:
            selected = list(self._index)
            rng.shuffle(selected)
            return selected

        groups = self._group_by_length()
        lengths = sorted(groups.keys())
        per_length, remainder = divmod(n, len(lengths))
        selected = []
        for i, length in enumerate(lengths):
            k = min(per_length + (1 if i < remainder else 0), len(groups[length]))
            selected.extend(rng.sample(groups[length], k))
        rng.shuffle(selected)
        return selected

    @staticmethod
    def _load(name: str, paths: list[str], scene_description: str | None) -> Scenario:
        return Scenario(
            name=name,
            frames=[PILImage.open(p).copy() for p in paths],
            scene_description=scene_description,
            paths=list(paths),
        )

    def entries(self, n: int | None = None, limit: int | None = None) -> list[_Entry]:
        # limit keeps only the first `limit` entries of the selection. With
        # n=None this is a prefix of the full-run order, so the subset's scenes
        # (and, in SwapDataset/CorruptDataset, their per-scene draws) match the
        # full-run CSV rows.
        rng = random.Random(self.seed)
        entries = self._select(n, rng)
        return entries if limit is None else entries[:limit]

    def sample(self, n: int | None = None, limit: int | None = None) -> list[Scenario]:
        return [self._load(name, paths, desc) for name, paths, desc in self.entries(n, limit)]

    def entry_by_name(self, name: str) -> "_Entry | None":
        for entry in self._index:
            if entry[0] == name:
                return entry
        return None

    def load_explicit_stimulus(
        self,
        name: str,
        shown_order: list[int],
        ground_truth: "bool | list[int] | tuple[int, int]",
    ) -> "BinaryScenario | PositionScenario":
        """Load a scene and reorder frames to match the exact shown order.

        Args:
            name: scene name (e.g. "scene_2_000590")
            shown_order: list of original frame indices in the order shown to
                         the annotator (e.g. [0, 1, 3, 2] for a swap at (2,3))
            ground_truth: bool for detect task, (i, j) tuple/list for localize
        """
        entry = self.entry_by_name(name)
        if entry is None:
            raise KeyError(f"Scene {name!r} not found in dataset index")
        _, paths, desc = entry
        # Map original frame index → path (handles any indexing scheme)
        stem_to_path = {int(Path(p).stem): p for p in paths}
        ordered_paths = [stem_to_path[idx] for idx in shown_order]
        frames = [PILImage.open(p).copy() for p in ordered_paths]
        if isinstance(ground_truth, bool):
            return BinaryScenario(name=name, frames=frames, anomaly=ground_truth, scene_description=desc, paths=ordered_paths)
        else:
            gt = tuple(ground_truth)
            return PositionScenario(name=name, frames=frames, position=(gt[0], gt[1]), scene_description=desc)


def swap_pair(
    frames: list[PILImage.Image], paths: list[str] | None, i: int
) -> tuple[list[PILImage.Image], list[str] | None, tuple[int, int]]:
    """Swap frames[i] and frames[i+1] (and the matching paths, if given).

    Public so callers that need an explicit or exhaustive swap position
    (e.g. an interpretability script comparing every adjacent-swap variant
    of a scene) don't have to reimplement this alongside SwapDataset.
    """
    frames = list(frames)
    paths = list(paths) if paths is not None else None
    frames[i], frames[i + 1] = frames[i + 1], frames[i]
    if paths is not None:
        paths[i], paths[i + 1] = paths[i + 1], paths[i]
    return frames, paths, (i, i + 1)


class SwapDataset:
    def __init__(self, dataset: Dataset):
        self._dataset = dataset
        self._seed = dataset.seed

    def _swap(
        self, frames: list[PILImage.Image], paths: list[str] | None, rng: random.Random
    ) -> tuple[list[PILImage.Image], list[str] | None, tuple[int, int]]:
        return swap_pair(frames, paths, rng.randrange(len(frames) - 1))

    def sample_binary(self, n: int | None = None, limit: int | None = None) -> list[BinaryScenario]:
        rng = random.Random(self._seed)
        result = []
        for s in self._dataset.sample(n, limit):
            if rng.random() < 0.5:
                frames, paths, _ = self._swap(s.frames, s.paths, rng)
                result.append(BinaryScenario(name=s.name, frames=frames, anomaly=True, scene_description=s.scene_description, paths=paths))
            else:
                paths = list(s.paths) if s.paths is not None else None
                result.append(BinaryScenario(name=s.name, frames=list(s.frames), anomaly=False, scene_description=s.scene_description, paths=paths))
        return result

    def sample_position(self, n: int | None = None, limit: int | None = None) -> list[PositionScenario]:
        rng = random.Random(self._seed)
        result = []
        for s in self._dataset.sample(n, limit):
            frames, _, position = self._swap(s.frames, s.paths, rng)
            result.append(PositionScenario(name=s.name, frames=frames, position=position, scene_description=s.scene_description))
        return result

    def sample_paired(self, n: int | None = None) -> list[PairedScenario]:
        """One (no-swap, swap) pair per sampled scene, sharing identical
        frames otherwise except for one randomly swapped adjacent pair.
        """
        rng = random.Random(self._seed)
        result = []
        for s in self._dataset.sample(n):
            yes_frames, _, swap_pos = swap_pair(s.frames, s.paths, rng.randrange(len(s.frames) - 1))
            result.append(PairedScenario(
                name=s.name,
                no_frames=list(s.frames),
                yes_frames=yes_frames,
                swap_pos=swap_pos,
                scene_description=s.scene_description,
            ))
        return result


class ShuffleDataset:
    def __init__(self, dataset: Dataset):
        self._dataset = dataset
        self._seed = dataset.seed

    def _derange(self, frames: list, rng: random.Random) -> list:
        indices = list(range(len(frames)))
        while True:
            rng.shuffle(indices)
            if all(i != j for i, j in enumerate(indices)):
                break
        return [frames[i] for i in indices]

    def sample_binary(self, n: int | None = None) -> list[BinaryScenario]:
        rng = random.Random(self._seed)
        result = []
        for s in self._dataset.sample(n):
            if rng.random() < 0.5:
                frames = self._derange(s.frames, rng)
                result.append(BinaryScenario(name=s.name, frames=frames, anomaly=True, scene_description=s.scene_description))
            else:
                result.append(BinaryScenario(name=s.name, frames=list(s.frames), anomaly=False, scene_description=s.scene_description))
        return result


CORRUPTIONS = ("flip", "shuffle", "selftile", "foreign")


def tile_shuffle(img: PILImage.Image, grid: int, seed: int) -> PILImage.Image:
    """Cut the image into a grid x grid set of tiles and rearrange them randomly.

    Tile boundaries use integer splits, so images whose sides are not divisible
    by `grid` get tiles that differ by at most one pixel; tiles are only swapped
    between slots of identical size, keeping the output the same size as the input.
    """
    a = np.asarray(img.convert("RGB"))
    ys = np.linspace(0, a.shape[0], grid + 1).astype(int)
    xs = np.linspace(0, a.shape[1], grid + 1).astype(int)
    slots = [(ys[r], ys[r + 1], xs[c], xs[c + 1]) for r in range(grid) for c in range(grid)]
    rng = np.random.default_rng(seed)
    # Group slots by shape so every tile lands in a slot of the same size.
    by_shape: dict[tuple[int, int], list[int]] = {}
    for k, (y0, y1, x0, x1) in enumerate(slots):
        by_shape.setdefault((y1 - y0, x1 - x0), []).append(k)
    out = a.copy()
    for ks in by_shape.values():
        for src, dst in zip(ks, rng.permutation(ks)):
            y0, y1, x0, x1 = slots[src]
            Y0, Y1, X0, X1 = slots[dst]
            out[Y0:Y1, X0:X1] = a[y0:y1, x0:x1]
    return PILImage.fromarray(out)


def self_tile(img: PILImage.Image) -> PILImage.Image:
    """Shrink the frame 2x and repeat it as four identical copies in a 2x2 grid
    (same output size; odd sizes get a one-pixel seam filled by edge copies)."""
    img = img.convert("RGB")
    w, h = img.size
    hw, hh = w // 2, h // 2
    small = img.resize((hw, hh), PILImage.Resampling.LANCZOS)
    out = PILImage.new("RGB", (w, h))
    for x in (0, w - hw):
        for y in (0, h - hh):
            out.paste(small, (x, y))
    return out


class CorruptDataset:
    """Replaces one frame with an anomalous version of itself.

    corruption="flip":    the frame flipped top-to-bottom (gravity upside down).
    corruption="shuffle": the frame cut into grid x grid tiles and randomly rearranged.
    corruption="selftile": the frame shrunk 2x and repeated as a 2x2 grid of identical copies.
    corruption="foreign": the frame replaced by a frame from another dataset, resized to
        the replaced frame's size (so image size and token count give no cue). The donor
        dataset is drawn once per scene, uniformly from `donor_pools` (seeded by the scene
        name), and stored on the scenario as `donor` so the prompt can name what kind of
        image to look for. Clean detect items get a donor too, so the prompt does not
        reveal whether a frame was replaced. The donor frame is drawn uniformly from that
        dataset's pool, seeded by scene name and frame index.

    The anomaly/position choices come from the same RNG stream for every corruption
    (the shuffle permutation is seeded from the scenario name and frame index, not
    from that stream; likewise the foreign donor draw), so all corruptions corrupt
    the same frames.
    """

    def __init__(
        self,
        dataset: Dataset,
        corruption: str = "flip",
        grid: int = 4,
        donor_pools: dict[str, list[str]] | None = None,
    ):
        if corruption not in CORRUPTIONS:
            raise ValueError(f"unknown corruption {corruption!r}; expected one of {CORRUPTIONS}")
        if corruption == "foreign" and not (donor_pools and all(donor_pools.values())):
            raise ValueError("corruption='foreign' needs non-empty donor_pools")
        self._dataset = dataset
        self._seed = dataset.seed
        self._corruption = corruption
        self._grid = grid
        self._donor_pools = donor_pools

    def corrupt_frame(self, img: PILImage.Image, name: str, i: int) -> PILImage.Image:
        if self._corruption == "flip":
            return img.transpose(PILImage.Transpose.FLIP_TOP_BOTTOM)
        if self._corruption == "selftile":
            return self_tile(img)
        seed = zlib.crc32(f"{self._seed}:{name}:{i}".encode())
        if self._corruption == "foreign":
            return self.donor_frame(img.size, name, seed)
        return tile_shuffle(img, self._grid, seed)

    def donor_for(self, name: str) -> str | None:
        """Donor dataset for a scene (None unless corruption='foreign')."""
        if self._corruption != "foreign":
            return None
        rng = random.Random(zlib.crc32(f"{self._seed}:{name}:donor".encode()))
        return rng.choice(sorted(self._donor_pools))

    def donor_path(self, name: str, seed: int) -> str:
        return random.Random(seed).choice(self._donor_pools[self.donor_for(name)])

    def donor_frame(self, size: tuple[int, int], name: str, seed: int) -> PILImage.Image:
        with PILImage.open(self.donor_path(name, seed)) as donor:
            return donor.convert("RGB").resize(size, PILImage.Resampling.LANCZOS)

    def _corrupt(self, frames: list[PILImage.Image], rng: random.Random, name: str) -> tuple[list[PILImage.Image], tuple[int, int]]:
        frames = list(frames)
        i = rng.randrange(len(frames))
        frames[i] = self.corrupt_frame(frames[i], name, i)
        return frames, (i, i)

    def sample_binary(self, n: int | None = None, limit: int | None = None) -> list[BinaryScenario]:
        rng = random.Random(self._seed)
        result = []
        for s in self._dataset.sample(n, limit=limit):
            if rng.random() < 0.5:
                frames, _ = self._corrupt(s.frames, rng, s.name)
                result.append(BinaryScenario(name=s.name, frames=frames, anomaly=True, scene_description=s.scene_description, donor=self.donor_for(s.name)))
            else:
                result.append(BinaryScenario(name=s.name, frames=list(s.frames), anomaly=False, scene_description=s.scene_description, donor=self.donor_for(s.name)))
        return result

    def sample_position(self, n: int | None = None, limit: int | None = None) -> list[PositionScenario]:
        rng = random.Random(self._seed)
        result = []
        for s in self._dataset.sample(n, limit=limit):
            frames, position = self._corrupt(s.frames, rng, s.name)
            result.append(PositionScenario(name=s.name, frames=frames, position=position, scene_description=s.scene_description, donor=self.donor_for(s.name)))
        return result


def donor_pools_from_config(cfg: dict) -> dict[str, list[str]] | None:
    """Frame-path pools for corruption='foreign', keyed by dataset name: one pool
    per dataset in cfg["donor_datasets"] (a list of names, or a mapping
    name -> prompt description), holding every frame of that dataset's first
    cfg["donor_limit"] scenes in run order (all scenes if unset)."""
    names = cfg.get("donor_datasets")
    if not names:
        return None
    import yaml
    root = Path(__file__).parent / "config" / "datasets"
    pools = {}
    for name in names:
        with open(root / f"{name}.yaml") as f:
            d = yaml.safe_load(f)
        ds = Dataset(d["path"], d["seq_len_min"], d["seq_len_max"], seed=cfg["seed"], manifest=d.get("manifest"))
        pools[name] = [p for _, paths, _ in ds.entries(limit=cfg.get("donor_limit")) for p in paths]
    return pools


def system_prompt_for(cfg: dict, scenario) -> str:
    """cfg["system_prompt"], with {donor} filled from cfg["donor_datasets"][scenario.donor]
    when the scenario has a donor (corruption='foreign')."""
    donor = getattr(scenario, "donor", None)
    if donor is None or not isinstance(cfg.get("donor_datasets"), dict):
        return cfg["system_prompt"]
    return cfg["system_prompt"].format(donor=cfg["donor_datasets"][donor])
