"""Corpus contrasts and streaming statistics. One observation per text."""

from __future__ import annotations

from dataclasses import dataclass
from functools import reduce

import numpy as np

from .networks import Network

METHODS = ("abs_t", "signed_t", "dim", "mean_diff")


@dataclass(frozen=True)
class Contrast:
    """Use a single control corpus or pool the texts of several controls."""

    target: str
    control: str | tuple[str, ...]
    method: str | None = None

    @property
    def controls(self):
        return (self.control,) if isinstance(self.control, str) else tuple(self.control)


@dataclass(frozen=True)
class Moments:
    """Store signed and magnitude statistics together to reuse the same forward pass."""

    count: int
    means: np.ndarray
    m2: np.ndarray
    edit_mean: np.ndarray

    @classmethod
    def batch(cls, pooled: np.ndarray, sites: np.ndarray | None = None) -> Moments:
        signed = pooled.astype(np.float64, copy=False)
        values = np.stack([signed, np.abs(signed)], axis=1)
        means = values.mean(axis=0)
        edit_mean = (
            means[0] if sites is None or sites is pooled else sites.mean(0, dtype=np.float64)
        )
        return cls(len(values), means, ((values - means) ** 2).sum(axis=0), edit_mean)

    def merge(self, other: Moments) -> Moments:
        count = self.count + other.count
        fraction = other.count / count
        delta = other.means - self.means
        return Moments(
            count,
            self.means + delta * fraction,
            self.m2 + other.m2 + delta**2 * self.count * fraction,
            self.edit_mean + (other.edit_mean - self.edit_mean) * fraction,
        )

    def variance_of_mean(self, index: int) -> np.ndarray:
        return self.m2[index] / (self.count * (self.count - 1))


def rank(name, target, controls, scores, method, top_k, *, positive_only=False):
    if isinstance(top_k, float) and 0 < top_k <= 1:
        top_k = max(1, int(scores.size * top_k))
    if type(top_k) is not int or top_k < 1:
        raise ValueError("Pass an integer top_k or a fraction in (0, 1]")
    if top_k > scores.size:
        raise ValueError(f"top_k={top_k} exceeds the model's {scores.size} units")
    if not np.isfinite(scores).all() or not scores.any():
        raise ValueError(f"No usable selectivity scores for {name!r}. Check the contrast.")
    key = np.abs(scores) if method == "dim" and not positive_only else scores
    order = np.argsort(-key.ravel(), kind="stable")[:top_k]
    if positive_only:
        order = order[scores.ravel()[order] > 0]
        if not order.size:
            raise ValueError(f"No positive scores for {name!r}")
    units = tuple(
        (int(i), int(j)) for i, j in zip(*np.unravel_index(order, scores.shape), strict=True)
    )
    return Network(name, target, controls, units, tuple(float(scores[u]) for u in units), method)


def select(
    groups: dict[str, Moments], name: str, contrast: Contrast, top_k, *, positive_only=False
):
    a = groups[contrast.target]
    b = reduce(Moments.merge, (groups[key] for key in contrast.controls))
    index = int(contrast.method == "abs_t")
    scores = a.means[index] - b.means[index]
    if contrast.method in ("abs_t", "signed_t"):
        se = np.sqrt(a.variance_of_mean(index) + b.variance_of_mean(index))
        scores = np.divide(scores, se, out=np.zeros_like(scores), where=se > 0)
    network = rank(
        name,
        contrast.target,
        contrast.controls,
        scores,
        contrast.method,
        top_k,
        positive_only=positive_only,
    )
    return network, Calibration(a.merge(b).edit_mean, a.edit_mean - b.edit_mean)


@dataclass(frozen=True)
class Calibration:
    """All candidate coordinates, including those needed for matched random controls."""

    mean: np.ndarray
    direction: np.ndarray
