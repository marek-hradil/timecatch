"""Constrained-decoding patterns — the single place that defines which answers a
model is allowed to give. vLLM matches the regex against the whole output, so a
pattern that enumerates the valid answers makes every other output impossible.

Localize patterns depend on the sequence length, so build one per scenario
(never one per batch: a batch-wide max length lets short sequences answer with
frames they don't have).
"""

DETECT_PATTERN = "yes|no"


def corrupt_localize_pattern(n_frames: int) -> str:
    """1-based index of a single frame: 1|2|...|n."""
    if n_frames < 1:
        raise ValueError(f"corrupt localize needs at least 1 frame, got {n_frames}")
    return "|".join(str(i) for i in range(1, n_frames + 1))


def swap_localize_pattern(n_frames: int) -> str:
    """1-based adjacent pair in ascending order: 1,2|2,3|...|n-1,n."""
    if n_frames < 2:
        raise ValueError(f"swap localize needs at least 2 frames, got {n_frames}")
    return "|".join(f"{i},{i + 1}" for i in range(1, n_frames))
