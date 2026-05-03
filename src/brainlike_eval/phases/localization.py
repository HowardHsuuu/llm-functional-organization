from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.stats import ttest_ind


CATEGORIES = ["language", "reasoning", "emotion", "tom"]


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


def topk_mask(t_values: np.ndarray, top_k_percent: float, *, use_abs: bool = True) -> np.ndarray:
    scores = np.abs(t_values) if use_abs else t_values
    threshold = np.percentile(scores, 100.0 - top_k_percent)
    return scores >= threshold


def iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    union = np.sum(mask_a | mask_b)
    return float(np.sum(mask_a & mask_b) / union) if union else 0.0


def run_localization(localizer_hs: dict[str, np.ndarray], *, layer: int = -1, top_k_percent: float = 1.0) -> dict:
    results: dict = {"selection": {"rule": "top_k_by_abs_t", "top_k_percent": top_k_percent}}
    masks: dict[str, np.ndarray] = {}
    t_values: dict[str, np.ndarray] = {}
    for category in CATEGORIES:
        target = localizer_hs.get(f"{category}_target")
        control = localizer_hs.get(f"{category}_control")
        if target is None or control is None:
            continue
        t = selectivity_t(target, control, layer)
        mask = topk_mask(t, top_k_percent, use_abs=True)
        signed = topk_mask(t, top_k_percent, use_abs=False)
        masks[category] = mask
        t_values[category] = t
        results[category] = {
            "n_selected": int(mask.sum()),
            "mean_abs_t": float(np.abs(t[mask]).mean()) if mask.any() else 0.0,
            "mean_signed_t": float(t[mask].mean()) if mask.any() else 0.0,
            "max_abs_t": float(np.abs(t).max()),
            "n_negative_in_abs_set": int(np.sum(t[mask] < 0)),
            "iou_abs_vs_signed": iou(mask, signed),
        }
    available = list(masks)
    results["pairwise_iou"] = {
        f"{a}_vs_{b}": iou(masks[a], masks[b])
        for a, b in combinations(available, 2)
    }
    results["neuron_sets"] = {
        category: np.where(mask)[0].astype(int).tolist()
        for category, mask in masks.items()
    }
    results["t_values"] = {category: values.tolist() for category, values in t_values.items()}
    results["per_layer"] = run_per_layer(localizer_hs, top_k_percent=top_k_percent)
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

