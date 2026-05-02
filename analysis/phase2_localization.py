"""
Phase 2: Contrast-Based Functional Localization

Uses paired stimuli (target vs control) per category.
Per dimension: Welch's t-test comparing target vs control activations.

[FIX 2025-04] Top-k% dimensions selected by |t|, not signed t.
  Signed t only captures target-preferring dims; abs t captures both
  target- and control-preferring dims, which are functionally equivalent
  for representing the contrast. fMRI uses signed because BOLD is
  physically one-sided; LLM activations have no such constraint.

Stored outputs:
  - neuron_sets:       indices selected by |t| (default, for downstream use)
  - neuron_sets_signed: indices selected by signed t (paper-legacy comparison)
  - t_values:          raw signed t per dim (available for custom analysis)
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
    """Signed Welch's t per dim. nan/inf -> 0. Vectorized + fp64."""
    T = target_H[:, layer, :].astype(np.float64)
    C = control_H[:, layer, :].astype(np.float64)
    t_values, _ = ttest_ind(T, C, axis=0, equal_var=False)
    t_values = np.nan_to_num(t_values, nan=0.0, posinf=0.0, neginf=0.0)
    return t_values


def select_network_mask(
    t_values: np.ndarray,
    top_k_percent: float = 1.0,
    use_abs: bool = True,
) -> np.ndarray:
    """
    Select top-k% dimensions.

    use_abs=True  (default, FIXED): top-k by |t|  — both target- and control-preferring
    use_abs=False (legacy/paper):   top-k by signed t — target-preferring only
    """
    scores = np.abs(t_values) if use_abs else t_values
    threshold = np.percentile(scores, 100 - top_k_percent)
    return scores >= threshold


def compute_overlap_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    intersection = np.sum(mask_a & mask_b)
    union = np.sum(mask_a | mask_b)
    return float(intersection / union) if union > 0 else 0.0


def run_phase2(
    localizer_hs: Dict[str, np.ndarray],
    analysis_layer: int = -1,
    top_k_percent: float = 1.0,
) -> Tuple[dict, Dict[str, np.ndarray]]:
    """
    Run contrast-based functional localization.

    Returns
    -------
    results : dict
        Includes selectivity stats, pairwise IoU, and BOTH neuron_sets
        (abs-based, default for downstream) and neuron_sets_signed (legacy).
    masks : Dict[str, np.ndarray]
        abs-based boolean masks. This is what Phase 3 / causal validation use.
    """
    print("=" * 60)
    print("Phase 2: Contrast-Based Functional Localization")
    print(f"  Selection rule: top {top_k_percent}% by |t|  (abs, fixed)")
    print("=" * 60)

    results = {}
    masks = {}
    masks_signed = {}
    t_values_all = {}

    print(f"\n--- Selectivity (Welch's t-test, top {top_k_percent}% by |t|) ---")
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
        t_values_all[cat] = t_vals

        mask_abs = select_network_mask(t_vals, top_k_percent, use_abs=True)
        mask_signed = select_network_mask(t_vals, top_k_percent, use_abs=False)
        masks[cat] = mask_abs
        masks_signed[cat] = mask_signed

        n_abs = int(np.sum(mask_abs))
        n_signed = int(np.sum(mask_signed))
        mean_abs_t = float(np.abs(t_vals)[mask_abs].mean()) if n_abs else 0
        mean_signed_t = float(t_vals[mask_abs].mean()) if n_abs else 0
        n_neg_in_abs_set = int(np.sum(t_vals[mask_abs] < 0))
        iou_abs_vs_signed = compute_overlap_iou(mask_abs, mask_signed)

        print(f"  {cat}: {n_abs} dims (abs), {n_signed} dims (signed)  "
              f"mean|t|={mean_abs_t:.3f}  mean_signed_t={mean_signed_t:.3f}  "
              f"max|t|={float(np.abs(t_vals).max()):.3f}  "
              f"n_negative_in_abs={n_neg_in_abs_set}  IoU(abs,signed)={iou_abs_vs_signed:.3f}")

        results[f"{cat}_n_selected"] = n_abs
        results[f"{cat}_n_selected_signed"] = n_signed
        results[f"{cat}_mean_abs_t"] = mean_abs_t
        results[f"{cat}_mean_signed_t"] = mean_signed_t
        results[f"{cat}_max_abs_t"] = float(np.abs(t_vals).max())
        results[f"{cat}_n_negative_in_abs_set"] = n_neg_in_abs_set
        results[f"{cat}_iou_abs_vs_signed"] = iou_abs_vs_signed

    # Pairwise overlap (IoU), using abs masks (the new default)
    available = [cat for cat in CATEGORIES if cat in masks]

    print("\n--- Pairwise Overlap (IoU, abs-based masks) ---")
    overlap_results = {}
    for i, j in combinations(available, 2):
        iou = compute_overlap_iou(masks[i], masks[j])
        overlap_results[f"{i}_vs_{j}"] = iou
        print(f"  {i} vs {j}: IoU = {iou:.4f}")
    results["pairwise_overlap_iou"] = overlap_results

    # Same for signed, for completeness
    overlap_signed = {}
    for i, j in combinations(available, 2):
        overlap_signed[f"{i}_vs_{j}"] = compute_overlap_iou(masks_signed[i], masks_signed[j])
    results["pairwise_overlap_iou_signed"] = overlap_signed

    # Dimension sharing stats (abs)
    if len(available) == 4:
        print("\n--- Dimension Sharing (abs-based) ---")
        all_masks = np.stack([masks[cat] for cat in available], axis=0)
        n_in = all_masks.sum(axis=0)
        for k in range(5):
            count = int(np.sum(n_in == k))
            if count > 0:
                label = "no network" if k == 0 else f"{k} network{'s' if k > 1 else ''}"
                print(f"  In {label}: {count} dims")
                results[f"dims_in_{k}_networks"] = count

    # Store indices (abs-based is the canonical downstream)
    neuron_sets = {cat: [int(d) for d in np.where(masks[cat])[0]] for cat in available}
    neuron_sets_signed = {cat: [int(d) for d in np.where(masks_signed[cat])[0]] for cat in available}
    results["neuron_sets"] = neuron_sets
    results["neuron_sets_signed"] = neuron_sets_signed

    # Also store raw t_values per cat (useful for downstream sanity checks)
    results["t_values"] = {cat: t_values_all[cat].tolist() for cat in available}

    return results, masks


def run_phase2_per_layer(
    localizer_hs: Dict[str, np.ndarray],
    top_k_percent: float = 1.0,
) -> dict:
    """
    Per-layer localization. Peak layer determined by mean |t| of top-k%
    (abs-based, consistent with new selection rule).
    """
    print("\n--- Per-Layer Localization (peak by mean|t|) ---")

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
            mask = select_network_mask(t_vals, top_k_percent, use_abs=True)
            n_selected = int(np.sum(mask))
            mean_abs_t = float(np.abs(t_vals)[mask].mean()) if n_selected else 0
            max_abs_t = float(np.abs(t_vals).max())
            mean_signed_t = float(t_vals[mask].mean()) if n_selected else 0
            layer_stats.append({
                "layer": layer,
                "n_selected": n_selected,
                "mean_t": mean_abs_t,          # primary: used for peak
                "mean_abs_t": mean_abs_t,      # explicit alias
                "mean_signed_t": mean_signed_t,
                "max_t": max_abs_t,            # primary: |t| max
                "max_abs_t": max_abs_t,
            })

        peak_layer = max(layer_stats, key=lambda x: x["mean_abs_t"])
        results[cat] = {
            "per_layer": layer_stats,
            "peak_layer": peak_layer["layer"],
            "peak_mean_t": peak_layer["mean_abs_t"],
        }
        print(f"  {cat}: peak at layer {peak_layer['layer']} (mean|t| = {peak_layer['mean_abs_t']:.3f})")

    return results