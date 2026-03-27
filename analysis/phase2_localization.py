"""
Phase 2: Contrast-Based Functional Localization

Uses paired stimuli (target vs control) per category.
Per dimension: Welch's t-test comparing target vs control activations.
Top-k% dimensions by positive t-value form the network mask.

Follows AlKhamissi et al. (2024) methodology.
"""

import numpy as np
from typing import Dict, List, Tuple
from itertools import combinations
from scipy.stats import ttest_ind


CATEGORIES = ["language", "reasoning", "emotion", "tom"]


def compute_selectivity_ttest(
    target_H: np.ndarray,
    control_H: np.ndarray,
    layer: int = -1,
) -> np.ndarray:
    T = target_H[:, layer, :]
    C = control_H[:, layer, :]
    D = T.shape[1]

    t_values = np.zeros(D)
    for d in range(D):
        t_val, _ = ttest_ind(T[:, d], C[:, d], equal_var=False)
        t_values[d] = t_val

    return t_values


def select_network_mask(
    t_values: np.ndarray,
    top_k_percent: float = 1.0,
) -> np.ndarray:
    threshold = np.percentile(t_values, 100 - top_k_percent)
    return t_values >= threshold


def compute_overlap_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    intersection = np.sum(mask_a & mask_b)
    union = np.sum(mask_a | mask_b)
    return float(intersection / union) if union > 0 else 0.0


def run_phase2(
    localizer_hs: Dict[str, np.ndarray],
    analysis_layer: int = -1,
    top_k_percent: float = 1.0,
) -> dict:
    """
    Run contrast-based functional localization.

    Args:
        localizer_hs: Dict with keys like "language_target", "language_control", etc.
        analysis_layer: which layer to analyze
        top_k_percent: percentage of top dimensions to select per network

    Returns:
        Dict with selectivity results, masks, and overlap analysis
    """
    print("=" * 60)
    print("Phase 2: Contrast-Based Functional Localization")
    print("=" * 60)

    results = {}
    masks = {}

    print(f"\n--- Selectivity (Welch's t-test, top {top_k_percent}%) ---")
    for cat in CATEGORIES:
        target_key = f"{cat}_target"
        control_key = f"{cat}_control"
        if target_key not in localizer_hs or control_key not in localizer_hs:
            print(f"  [SKIP] {cat}: missing target or control")
            continue

        t_vals = compute_selectivity_ttest(
            localizer_hs[target_key],
            localizer_hs[control_key],
            layer=analysis_layer,
        )
        mask = select_network_mask(t_vals, top_k_percent)

        masks[cat] = mask
        n_selected = int(np.sum(mask))
        t_mean = float(t_vals[mask].mean()) if n_selected > 0 else 0
        print(f"  {cat}: {n_selected} dims selected, mean t = {t_mean:.3f}, max t = {t_vals.max():.3f}")

        results[f"{cat}_n_selected"] = n_selected
        results[f"{cat}_mean_t"] = t_mean
        results[f"{cat}_max_t"] = float(t_vals.max())

    # Pairwise overlap (IoU)
    available = [cat for cat in CATEGORIES if cat in masks]

    print("\n--- Pairwise Overlap (IoU) ---")
    overlap_results = {}
    for i, j in combinations(available, 2):
        iou = compute_overlap_iou(masks[i], masks[j])
        overlap_results[f"{i}_vs_{j}"] = iou
        print(f"  {i} vs {j}: IoU = {iou:.4f}")
    results["pairwise_overlap_iou"] = overlap_results

    # Dimension sharing stats
    if len(available) == 4:
        print("\n--- Dimension Sharing ---")
        all_masks = np.stack([masks[cat] for cat in available], axis=0)
        n_in = all_masks.sum(axis=0)
        for k in range(5):
            count = int(np.sum(n_in == k))
            if count > 0:
                label = "no network" if k == 0 else f"{k} network{'s' if k > 1 else ''}"
                print(f"  In {label}: {count} dims")
                results[f"dims_in_{k}_networks"] = count

    # Store masks as selected dimension indices (for Phase 3)
    neuron_sets = {}
    for cat in available:
        neuron_sets[cat] = [int(d) for d in np.where(masks[cat])[0]]
    results["neuron_sets"] = neuron_sets

    return results, masks


def run_phase2_per_layer(
    localizer_hs: Dict[str, np.ndarray],
    top_k_percent: float = 1.0,
) -> dict:
    """
    Run localization per layer to find where functional specialization peaks.
    """
    print("\n--- Per-Layer Localization ---")

    first_key = [k for k in localizer_hs if k.endswith("_target")][0]
    num_layers = localizer_hs[first_key].shape[1]

    results = {}
    for cat in CATEGORIES:
        target_key = f"{cat}_target"
        control_key = f"{cat}_control"
        if target_key not in localizer_hs or control_key not in localizer_hs:
            continue

        layer_stats = []
        for layer in range(num_layers):
            t_vals = compute_selectivity_ttest(
                localizer_hs[target_key],
                localizer_hs[control_key],
                layer=layer,
            )
            mask = select_network_mask(t_vals, top_k_percent)
            n_selected = int(np.sum(mask))
            mean_t = float(t_vals[mask].mean()) if n_selected > 0 else 0
            max_t = float(t_vals.max())
            layer_stats.append({"layer": layer, "n_selected": n_selected, "mean_t": mean_t, "max_t": max_t})

        peak_layer = max(layer_stats, key=lambda x: x["mean_t"])
        results[cat] = {"per_layer": layer_stats, "peak_layer": peak_layer["layer"], "peak_mean_t": peak_layer["mean_t"]}
        print(f"  {cat}: peak at layer {peak_layer['layer']} (mean t = {peak_layer['mean_t']:.3f})")

    return results