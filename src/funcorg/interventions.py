"""Interventions and layer-matched random controls."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite

import numpy as np
import torch

from .localization import Calibration
from .sites import hooks

STATIC = ("mean", "zero", "steer")
PAIRED = ("patch", "restore")


def validate(intervention, alpha, *, paired=False):
    choices = STATIC + PAIRED if paired else STATIC
    if intervention not in choices:
        raise ValueError(f"Choose one of {choices}. For donor activations use evaluate_pairs().")
    if not isfinite(alpha) or (intervention != "steer" and alpha != 1.0):
        raise ValueError("alpha must be finite and is only configurable for steering")


def sample_like(network, width, rng):
    return tuple(
        (layer, int(d))
        for layer, n in network.layer_counts.items()
        for d in rng.choice(width, n, replace=False)
    )


@dataclass(frozen=True)
class Edit:
    kind: str
    units: tuple[tuple[int, int], ...]
    calibration: Calibration
    alpha: float

    @property
    def columns(self):
        dims = defaultdict(list)
        for layer, dim in self.units:
            dims[layer].append(dim)
        return dict(dims)

    def apply(self, model, site, *, last=None, donor=None):
        """Edit all positions unless a specific prompt endpoint was supplied."""
        dims = self.columns

        def change(layer, hidden):
            columns = dims[layer]
            if hidden.size(-1) != self.calibration.mean.shape[-1]:
                raise ValueError("Activation width changed since localization")
            edited = hidden.clone()
            view = edited if last is None else edited[:, last, :]
            if self.kind == "zero":
                view[..., columns] = 0
            elif self.kind in PAIRED:
                if donor is None:
                    raise ValueError("Patching requires paired prompts")
                values = donor[layer] if last is None else donor[layer][:, columns]
                view[..., columns] = values.to(hidden)
            else:
                matrix = (
                    self.calibration.direction if self.kind == "steer" else self.calibration.mean
                )
                values = torch.as_tensor(
                    matrix[layer, columns], device=hidden.device, dtype=hidden.dtype
                )
                if self.kind == "steer":
                    view[..., columns] += self.alpha * values
                else:
                    view[..., columns] = values
            return edited

        return hooks(model, site, change, dims)


def evaluate_networks(study, score, intervention, alpha, n_random, seed, *, position=None):
    """Reuse baseline and each random draw across tasks."""
    paired = position is not None
    validate(intervention, alpha, paired=paired)
    rng = control_rng(n_random, seed)
    return _evaluate(study, score, intervention, alpha, n_random, seed, rng, position)


def control_rng(n_random, seed):
    if type(n_random) is not int or n_random < 0:
        raise ValueError("n_random must be a nonnegative integer")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer from 0 to 2**32 - 1")
    return np.random.default_rng(seed)


def effect_row(
    network, site, task, metric, intervention, alpha, position, original, edited, controls, seed
):
    drop = original - edited
    random_drops = [original - control for control in controls]
    avg = float(np.mean(random_drops)) if controls else None
    return {
        "network": network.name,
        "method": network.method,
        "site": site,
        "task": task,
        "intervention": intervention,
        "alpha": alpha if intervention == "steer" else None,
        "position": position,
        "metric": metric,
        "baseline": original,
        "intervened": edited,
        "change": -drop,
        "drop": drop,
        "random_drops": random_drops,
        "random_mean_drop": avg,
        "excess_drop": drop - avg if controls else None,
        "seed": seed,
    }


def _evaluate(study, score, intervention, alpha, n_random, seed, rng, position):
    def run(edit):
        values = score(edit)
        for task, value in values.items():
            if not isfinite(value):
                raise ValueError(f"Non-finite score for task {task!r}")
        return values

    results = []
    baseline = run(None)
    for network in study.networks.values():
        calibration = study._calibration[network.name]
        edited = run(Edit(intervention, network.units, calibration, alpha))
        controls = []
        for _ in range(n_random):
            units = sample_like(network, study.width, rng)
            controls.append(run(Edit(intervention, units, calibration, alpha)))
        for task, original in baseline.items():
            results.append(
                effect_row(
                    network,
                    study.site,
                    task,
                    "answer_margin" if position else "custom",
                    intervention,
                    alpha,
                    position or "all",
                    original,
                    edited[task],
                    [ctrl[task] for ctrl in controls],
                    seed,
                )
            )
    return results
