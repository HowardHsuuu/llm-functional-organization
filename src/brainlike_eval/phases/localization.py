from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.stats import ttest_ind


CATEGORIES = ["language", "reasoning", "emotion", "tom"]
LAYER_UNIT_METHODS = {"layer_unit_abs_t", "layer_unit_signed_t", "layer_unit_dim"}


def resolve_layer(layer: int, n_layers: int) -> int:
    return n_layers + layer if layer < 0 else layer


def selectivity_t(target: np.ndarray, control: np.ndarray, layer: int) -> np.ndarray:
    layer = resolve_layer(layer, target.shape[1])
    t_values, _ = ttest_ind(
        target[:, layer, :].astype(np.float64),
        control[:, layer, :].astype(np.float64),
        axis=0,
        equal_var=False,
    )
    return np.nan_to_num(t_values, nan=0.0, posinf=0.0, neginf=0.0)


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


def selectivity_dim(target: np.ndarray, control: np.ndarray, layer: int) -> np.ndarray:
    layer = resolve_layer(layer, target.shape[1])
    diff = target[:, layer, :].astype(np.float64).mean(axis=0) - control[:, layer, :].astype(np.float64).mean(axis=0)
    return np.nan_to_num(diff, nan=0.0, posinf=0.0, neginf=0.0)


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


def topk_mask(t_values: np.ndarray, top_k_percent: float, *, use_abs: bool = True) -> np.ndarray:
    scores = np.abs(t_values) if use_abs else t_values
    threshold = np.percentile(scores, 100.0 - top_k_percent)
    return scores >= threshold


def iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    union = np.sum(mask_a | mask_b)
    return float(np.sum(mask_a & mask_b) / union) if union else 0.0


def _top_layer_units(scores: np.ndarray, method: str, top_k_percent: float) -> np.ndarray:
    n_units = scores.size
    k = max(1, int(round(top_k_percent / 100.0 * n_units)))
    return rank_layer_unit_scores(scores, method)[:k]


def _layer_unit_summary(scores: np.ndarray, units: np.ndarray, method: str) -> dict:
    if units.size == 0:
        selected = np.asarray([], dtype=np.float64)
        layer_counts: dict[str, int] = {}
    else:
        selected = scores[units[:, 0], units[:, 1]]
        unique_layers, counts = np.unique(units[:, 0], return_counts=True)
        layer_counts = {str(int(layer)): int(count) for layer, count in zip(unique_layers, counts, strict=False)}
    return {
        "selection_rule": method,
        "score_shape": list(scores.shape),
        "n_selected": int(len(units)),
        "mean_score": float(np.mean(selected)) if selected.size else 0.0,
        "mean_abs_score": float(np.mean(np.abs(selected))) if selected.size else 0.0,
        "max_score": float(np.max(scores)),
        "min_score": float(np.min(scores)),
        "n_negative_selected": int(np.sum(selected < 0)),
        "layer_counts": layer_counts,
        "top_units": units[: min(20, len(units))].astype(int).tolist(),
    }


def run_localization(localizer_hs: dict[str, np.ndarray], *, layer: int = -1, top_k_percent: float = 1.0) -> dict:
    results: dict = {
        "selection": {
            "t_test_rule": "top_k_by_abs_t",
            "signed_t_test_rule": "top_k_by_signed_t",
            "dim_rule": "top_k_by_abs_mean_difference",
            "layer_unit_abs_t_rule": "global_top_layer_dim_by_t_over_abs_activation",
            "layer_unit_signed_t_rule": "global_top_layer_dim_by_signed_t",
            "layer_unit_dim_rule": "global_top_layer_dim_by_abs_mean_difference",
            "top_k_percent": top_k_percent,
        },
        "localizer_methods": [
            "t_test",
            "signed_t_test",
            "dim",
            "layer_unit_abs_t",
            "layer_unit_signed_t",
            "layer_unit_dim",
        ],
    }
    masks: dict[str, np.ndarray] = {}
    signed_masks: dict[str, np.ndarray] = {}
    dim_masks: dict[str, np.ndarray] = {}
    layer_unit_masks: dict[str, dict[str, np.ndarray]] = {method: {} for method in LAYER_UNIT_METHODS}
    t_values: dict[str, np.ndarray] = {}
    dim_values: dict[str, np.ndarray] = {}
    layer_unit_sets: dict[str, dict[str, list[list[int]]]] = {method: {} for method in LAYER_UNIT_METHODS}
    for category in CATEGORIES:
        target = localizer_hs.get(f"{category}_target")
        control = localizer_hs.get(f"{category}_control")
        if target is None or control is None:
            continue
        t = selectivity_t(target, control, layer)
        mask = topk_mask(t, top_k_percent, use_abs=True)
        signed = topk_mask(t, top_k_percent, use_abs=False)
        dim = selectivity_dim(target, control, layer)
        dim_mask = topk_mask(dim, top_k_percent, use_abs=True)
        masks[category] = mask
        signed_masks[category] = signed
        dim_masks[category] = dim_mask
        t_values[category] = t
        dim_values[category] = dim
        layer_unit_payload = {}
        for method in sorted(LAYER_UNIT_METHODS):
            scores = layer_unit_scores(target, control, method)
            units = _top_layer_units(scores, method, top_k_percent)
            unit_mask = np.zeros(scores.shape, dtype=bool)
            unit_mask[units[:, 0], units[:, 1]] = True
            layer_unit_masks[method][category] = unit_mask
            layer_unit_sets[method][category] = units.astype(int).tolist()
            layer_unit_payload[method] = _layer_unit_summary(scores, units, method)
        results[category] = {
            "n_selected": int(mask.sum()),
            "mean_abs_t": float(np.abs(t[mask]).mean()) if mask.any() else 0.0,
            "mean_signed_t": float(t[mask].mean()) if mask.any() else 0.0,
            "max_abs_t": float(np.abs(t).max()),
            "n_negative_in_abs_set": int(np.sum(t[mask] < 0)),
            "iou_abs_vs_signed": iou(mask, signed),
            "signed_t_test": {
                "selection_rule": "top_k_by_signed_t",
                "n_selected": int(signed.sum()),
                "mean_signed_t": float(t[signed].mean()) if signed.any() else 0.0,
                "mean_abs_t": float(np.abs(t[signed]).mean()) if signed.any() else 0.0,
                "min_signed_t": float(t[signed].min()) if signed.any() else 0.0,
                "max_signed_t": float(t[signed].max()) if signed.any() else 0.0,
            },
            "dim": {
                "n_selected": int(dim_mask.sum()),
                "mean_abs_diff": float(np.abs(dim[dim_mask]).mean()) if dim_mask.any() else 0.0,
                "mean_signed_diff": float(dim[dim_mask].mean()) if dim_mask.any() else 0.0,
                "max_abs_diff": float(np.abs(dim).max()),
                "iou_with_t_test": iou(mask, dim_mask),
            },
            "layer_unit": layer_unit_payload,
        }
    available = list(masks)
    results["pairwise_iou"] = {
        f"{a}_vs_{b}": iou(masks[a], masks[b])
        for a, b in combinations(available, 2)
    }
    signed_available = list(signed_masks)
    results["signed_t_test_pairwise_iou"] = {
        f"{a}_vs_{b}": iou(signed_masks[a], signed_masks[b])
        for a, b in combinations(signed_available, 2)
    }
    dim_available = list(dim_masks)
    results["dim_pairwise_iou"] = {
        f"{a}_vs_{b}": iou(dim_masks[a], dim_masks[b])
        for a, b in combinations(dim_available, 2)
    }
    results["neuron_sets"] = {
        category: np.where(mask)[0].astype(int).tolist()
        for category, mask in masks.items()
    }
    results["signed_t_test_neuron_sets"] = {
        category: np.where(mask)[0].astype(int).tolist()
        for category, mask in signed_masks.items()
    }
    results["dim_neuron_sets"] = {
        category: np.where(mask)[0].astype(int).tolist()
        for category, mask in dim_masks.items()
    }
    for method in sorted(LAYER_UNIT_METHODS):
        results[f"{method}_neuron_sets"] = layer_unit_sets[method]
        available_units = list(layer_unit_masks[method])
        results[f"{method}_pairwise_iou"] = {
            f"{a}_vs_{b}": iou(layer_unit_masks[method][a], layer_unit_masks[method][b])
            for a, b in combinations(available_units, 2)
        }
    results["t_values"] = {category: values.tolist() for category, values in t_values.items()}
    results["dim_values"] = {category: values.tolist() for category, values in dim_values.items()}
    results["per_layer"] = run_per_layer(localizer_hs, top_k_percent=top_k_percent)
    results["per_layer_dim"] = run_per_layer_dim(localizer_hs, top_k_percent=top_k_percent)
    return results


def run_per_layer(localizer_hs: dict[str, np.ndarray], *, top_k_percent: float = 1.0) -> dict:
    first = next((arr for key, arr in localizer_hs.items() if key.endswith("_target")), None)
    if first is None:
        return {}
    out = {}
    for category in CATEGORIES:
        target = localizer_hs.get(f"{category}_target")
        control = localizer_hs.get(f"{category}_control")
        if target is None or control is None:
            continue
        layers = []
        for layer in range(first.shape[1]):
            t = selectivity_t(target, control, layer)
            mask = topk_mask(t, top_k_percent, use_abs=True)
            layers.append({
                "layer": layer,
                "n_selected": int(mask.sum()),
                "mean_abs_t": float(np.abs(t[mask]).mean()) if mask.any() else 0.0,
                "max_abs_t": float(np.abs(t).max()),
            })
        peak = max(layers, key=lambda item: item["mean_abs_t"])
        out[category] = {"layers": layers, "peak_layer": peak["layer"], "peak_mean_abs_t": peak["mean_abs_t"]}
    return out


def run_per_layer_dim(localizer_hs: dict[str, np.ndarray], *, top_k_percent: float = 1.0) -> dict:
    first = next((arr for key, arr in localizer_hs.items() if key.endswith("_target")), None)
    if first is None:
        return {}
    out = {}
    for category in CATEGORIES:
        target = localizer_hs.get(f"{category}_target")
        control = localizer_hs.get(f"{category}_control")
        if target is None or control is None:
            continue
        layers = []
        for layer in range(first.shape[1]):
            diff = selectivity_dim(target, control, layer)
            mask = topk_mask(diff, top_k_percent, use_abs=True)
            layers.append({
                "layer": layer,
                "n_selected": int(mask.sum()),
                "mean_abs_diff": float(np.abs(diff[mask]).mean()) if mask.any() else 0.0,
                "max_abs_diff": float(np.abs(diff).max()),
            })
        peak = max(layers, key=lambda item: item["mean_abs_diff"])
        out[category] = {
            "layers": layers,
            "peak_layer": peak["layer"],
            "peak_mean_abs_diff": peak["mean_abs_diff"],
        }
    return out
