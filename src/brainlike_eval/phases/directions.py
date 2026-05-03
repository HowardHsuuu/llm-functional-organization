from __future__ import annotations

import numpy as np

from brainlike_eval.data.loaders import CATEGORIES
from brainlike_eval.phases.localization import resolve_layer


def dim_select(
    target: np.ndarray,
    control: np.ndarray,
    *,
    k_percent: float = 1.0,
    k_count: int | None = None,
) -> np.ndarray:
    diff = target.astype(np.float64).mean(axis=0) - control.astype(np.float64).mean(axis=0)
    k = k_count if k_count is not None else max(1, int(round(k_percent / 100.0 * diff.shape[0])))
    return np.argsort(np.abs(diff))[::-1][:k]


def mean_diff_direction(target: np.ndarray, control: np.ndarray, *, normalize: bool = True) -> np.ndarray:
    direction = target.astype(np.float64).mean(axis=0) - control.astype(np.float64).mean(axis=0)
    if normalize:
        norm = np.linalg.norm(direction)
        if norm > 1e-12:
            direction = direction / norm
    return direction


def leace_direction(
    target: np.ndarray,
    control: np.ndarray,
    *,
    shrinkage: float = 0.1,
    normalize: bool = True,
) -> np.ndarray:
    target = target.astype(np.float64)
    control = control.astype(np.float64)
    mu_t = target.mean(axis=0)
    mu_c = control.mean(axis=0)
    raw = mu_t - mu_c
    target_centered = target - mu_t
    control_centered = control - mu_c
    denom = max(1, len(target) + len(control) - 2)
    pooled = (target_centered.T @ target_centered + control_centered.T @ control_centered) / denom
    width = pooled.shape[0]
    pooled = (1.0 - shrinkage) * pooled + shrinkage * np.trace(pooled) / max(1, width) * np.eye(width)
    try:
        direction = np.linalg.solve(pooled, raw)
    except np.linalg.LinAlgError:
        direction = raw
    if normalize:
        norm = np.linalg.norm(direction)
        if norm > 1e-12:
            direction = direction / norm
    return direction


def per_layer_directions(
    target_hs: np.ndarray,
    control_hs: np.ndarray,
    *,
    method: str = "mean_diff",
    shrinkage: float = 0.1,
) -> dict[int, np.ndarray]:
    fn = leace_direction if method == "leace" else mean_diff_direction
    out = {}
    for layer in range(target_hs.shape[1]):
        if method == "leace":
            out[layer] = fn(target_hs[:, layer, :], control_hs[:, layer, :], shrinkage=shrinkage)
        else:
            out[layer] = fn(target_hs[:, layer, :], control_hs[:, layer, :])
    return out


def run_directional_localization(
    localizer_hs: dict[str, np.ndarray],
    *,
    layer: int = -1,
    k_percent: float = 1.0,
    methods: tuple[str, ...] = ("dim", "mean_diff", "leace"),
) -> dict:
    first = next(iter(localizer_hs.values()))
    resolved_layer = resolve_layer(layer, first.shape[1])
    results: dict = {"layer": resolved_layer, "k_percent": k_percent, "domains": {}}
    for domain in CATEGORIES:
        target = localizer_hs.get(f"{domain}_target")
        control = localizer_hs.get(f"{domain}_control")
        if target is None or control is None:
            continue
        item: dict = {}
        if "dim" in methods:
            selected = dim_select(target[:, resolved_layer, :], control[:, resolved_layer, :], k_percent=k_percent)
            item["dim_select"] = {
                "neuron_set": selected.astype(int).tolist(),
                "n_selected": int(len(selected)),
            }
        if "mean_diff" in methods:
            directions = per_layer_directions(target, control, method="mean_diff")
            item["mean_diff"] = _direction_summary(directions)
        if "leace" in methods:
            directions = per_layer_directions(target, control, method="leace")
            item["leace"] = _direction_summary(directions)
        results["domains"][domain] = item
    return results


def _direction_summary(directions: dict[int, np.ndarray]) -> dict:
    norms = {layer: float(np.linalg.norm(direction)) for layer, direction in directions.items()}
    return {
        "n_layers": len(directions),
        "norm_min": min(norms.values()) if norms else 0.0,
        "norm_max": max(norms.values()) if norms else 0.0,
        "directions": {str(layer): direction.tolist() for layer, direction in directions.items()},
    }


def probe_direction(x: np.ndarray, y: np.ndarray, *, seed: int = 42) -> tuple[np.ndarray, float]:
    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(max_iter=1000, random_state=seed)
    clf.fit(x, y)
    direction = clf.coef_[0].astype(np.float64)
    norm = np.linalg.norm(direction)
    if norm > 1e-12:
        direction = direction / norm
    return direction, float(clf.score(x, y))
