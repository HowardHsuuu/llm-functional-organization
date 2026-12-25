"""Comparison of coordinates at a common model site."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class Network:
    """Ranked (zero-based block index, hidden dimension) pairs from a single study."""

    name: str
    target: str
    controls: tuple[str, ...]
    units: tuple[tuple[int, int], ...]
    scores: tuple[float, ...]
    method: str = "abs_t"

    @property
    def layer_counts(self) -> dict[int, int]:
        return dict(sorted(Counter(layer for layer, _ in self.units).items()))


def compare(a: Network, b: Network, width: int) -> dict:
    left, right = set(a.units), set(b.units)
    shared = len(left & right)
    union = len(left | right)
    counts = b.layer_counts
    expected = sum(n * counts.get(layer, 0) / width for layer, n in a.layer_counts.items())
    return {
        "a": a.name,
        "b": b.name,
        "method_a": a.method,
        "method_b": b.method,
        "size_a": len(left),
        "size_b": len(right),
        "fraction_of_a_shared": shared / len(left),
        "fraction_of_b_shared": shared / len(right),
        "intersection": shared,
        "union": union,
        "jaccard": shared / union,
        "dice": 2 * shared / (len(left) + len(right)),
        "expected_intersection": expected,
    }
