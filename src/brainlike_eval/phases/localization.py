from __future__ import annotations

import numpy as np
from scipy.stats import ttest_ind


CATEGORIES = ["language", "reasoning", "emotion", "tom"]
LAYER_UNIT_METHODS = {"layer_unit_abs_t", "layer_unit_signed_t", "layer_unit_dim"}


def resolve_layer(layer: int, n_layers: int) -> int:
    return n_layers + layer if layer < 0 else layer


def selectivity_t_all_layers(target: np.ndarray, control: np.ndarray) -> np.ndarray:
    t_values, _ = ttest_ind(
        target.astype(np.float64),
        control.astype(np.float64),
        axis=0,
        equal_var=False,
    )
    return np.nan_to_num(t_values, nan=0.0, posinf=0.0, neginf=0.0)


def selectivity_abs_activation_t_all_layers(target: np.ndarray, control: np.ndarray) -> np.ndarray:
    """AlKhamissi-style t-test over absolute activation magnitudes."""

    t_values, _ = ttest_ind(
        np.abs(target).astype(np.float64),
        np.abs(control).astype(np.float64),
        axis=0,
        equal_var=False,
    )
    return np.nan_to_num(t_values, nan=0.0, posinf=0.0, neginf=0.0)


def selectivity_dim_all_layers(target: np.ndarray, control: np.ndarray) -> np.ndarray:
    diff = target.astype(np.float64).mean(axis=0) - control.astype(np.float64).mean(axis=0)
    return np.nan_to_num(diff, nan=0.0, posinf=0.0, neginf=0.0)


def is_layer_unit_method(method: str) -> bool:
    return method in LAYER_UNIT_METHODS


def layer_unit_scores(target: np.ndarray, control: np.ndarray, method: str) -> np.ndarray:
    if method == "layer_unit_abs_t":
        return selectivity_abs_activation_t_all_layers(target, control)
    if method == "layer_unit_signed_t":
        return selectivity_t_all_layers(target, control)
    if method == "layer_unit_dim":
        return selectivity_dim_all_layers(target, control)
    raise ValueError(f"Unsupported layer-unit localizer method: {method}")


def rank_layer_unit_scores(scores: np.ndarray, method: str) -> np.ndarray:
    flat = scores.reshape(-1)
    if method == "layer_unit_dim":
        flat_order = np.argsort(np.abs(flat))[::-1]
    elif method in {"layer_unit_abs_t", "layer_unit_signed_t"}:
        flat_order = np.argsort(flat)[::-1]
    else:
        raise ValueError(f"Unsupported layer-unit localizer method: {method}")
    layers, dims = np.unravel_index(flat_order, scores.shape)
    return np.stack([layers, dims], axis=1).astype(np.int32)
