"""Split one experiment into k contiguous parts ("shards") so no batch job runs too long.

Scenarios (and every random draw: swap labels, corruption positions, foreign donors,
few-shot examples) are produced for the whole run first, then sliced. Part i of k is
therefore row-for-row identical to rows start..end of an unsharded run, and
concatenating parts 1..k in order reproduces the unsharded CSV.

Spec format: "i/k" with 1 <= i <= k (1-based), e.g. --shard 2/6.
Output directories get "_part<i>of<k>" before the timestamp; scripts/collect_outputs.py
merges the parts back into one CSV.
"""


def parse_shard(spec: str | None) -> tuple[int, int] | None:
    if not spec:
        return None
    i, k = (int(x) for x in spec.split("/"))
    if not 1 <= i <= k:
        raise ValueError(f"bad shard {spec!r}: need 1 <= i <= k")
    return i, k


def shard_bounds(n: int, i: int, k: int) -> tuple[int, int]:
    """[start, end) of part i (1-based) of k over n items; sizes differ by at most 1."""
    return (i - 1) * n // k, i * n // k


def apply_shard(items: list, spec: str | None) -> tuple[list, str]:
    """(slice of items, name tag) for the shard spec; (items, "") without one."""
    shard = parse_shard(spec)
    if shard is None:
        return items, ""
    i, k = shard
    start, end = shard_bounds(len(items), i, k)
    return items[start:end], f"_part{i}of{k}"
