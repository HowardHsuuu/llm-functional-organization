"""
Phase 2: Functional Localization

Identifies task-specific neurons (dimensions) using two selectivity metrics:
  - Mean Activation Difference (control-level, à la RSN)
  - AUROC One-vs-All (information-level, à la Reichman's ML-AURA)

Also computes dual-metric overlap and cross-category overlap as
decision points for Phase 3 feasibility.

Note on residual stream: these dimensions don't have a privileged basis
(unlike MLP neurons post-ReLU). The AUROC metric is more robust here
since it only depends on rank ordering, not absolute activation magnitudes.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from itertools import combinations


def compute_selectivity_mean_diff(
    hidden_states_dict: Dict[str, np.ndarray],
    target_category: str,
    layer: int = -1,
) -> np.ndarray:
    """
    Compute mean activation difference selectivity for each dimension.

    s_d^(c)_mean = mean(a_d^(c)) - mean(a_d^(others))

    Args:
        hidden_states_dict: Dict[str, ndarray (N, L, D)]
        target_category: Category to compute selectivity for
        layer: Which layer

    Returns:
        selectivity: ndarray of shape (D,) — positive = selective for target
    """
    target_H = hidden_states_dict[target_category][:, layer, :]  # (N_c, D)
    other_parts = [
        hs[:, layer, :] for cat, hs in hidden_states_dict.items()
        if cat != target_category
    ]
    other_H = np.concatenate(other_parts, axis=0)  # (N_others, D)

    mean_target = target_H.mean(axis=0)  # (D,)
    mean_others = other_H.mean(axis=0)   # (D,)

    return mean_target - mean_others


def compute_selectivity_auroc(
    hidden_states_dict: Dict[str, np.ndarray],
    target_category: str,
    layer: int = -1,
) -> np.ndarray:
    """
    Compute AUROC-based one-vs-all selectivity for each dimension.

    For each dimension d, compute AUROC of classifying target vs. others
    based on activation value alone.

    AUROC = P(a_d^(target) > a_d^(other)) for a random pair.
    Efficient computation via Mann-Whitney U statistic.

    Args:
        hidden_states_dict: Dict[str, ndarray (N, L, D)]
        target_category: Category to compute selectivity for
        layer: Which layer

    Returns:
        auroc: ndarray of shape (D,) — 0.5 = no discrimination, 1.0 = perfect
    """
    target_H = hidden_states_dict[target_category][:, layer, :]  # (N_c, D)
    other_parts = [
        hs[:, layer, :] for cat, hs in hidden_states_dict.items()
        if cat != target_category
    ]
    other_H = np.concatenate(other_parts, axis=0)  # (N_others, D)

    n_target = len(target_H)
    n_others = len(other_H)
    D = target_H.shape[1]

    auroc = np.zeros(D)

    for d in range(D):
        # Mann-Whitney U statistic (vectorized)
        target_vals = target_H[:, d]
        other_vals = other_H[:, d]

        # Count how many target > other pairs
        # Efficient: use rank-based computation
        combined = np.concatenate([target_vals, other_vals])
        ranks = _rank_data(combined)
        target_rank_sum = ranks[:n_target].sum()

        # U statistic
        U = target_rank_sum - n_target * (n_target + 1) / 2
        auroc[d] = U / (n_target * n_others)

    return auroc


def _rank_data(data: np.ndarray) -> np.ndarray:
    """Compute ranks (1-based) with average ties."""
    n = len(data)
    order = data.argsort()
    ranks = np.empty(n)
    ranks[order] = np.arange(1, n + 1, dtype=float)

    # Handle ties: average rank for tied values
    sorted_data = data[order]
    i = 0
    while i < n:
        j = i
        while j < n and sorted_data[j] == sorted_data[i]:
            j += 1
        if j > i + 1:
            avg_rank = (ranks[order[i:j]]).mean()
            ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def select_top_k_neurons(
    selectivity: np.ndarray,
    k: int = 200,
    num_layers: int = None,
    hidden_size: int = None,
) -> List[Tuple[int, int]]:
    """
    Select top-k neurons (layer, dimension) with highest selectivity.

    If selectivity is 1D (single layer), returns (0, dim) tuples.
    If selectivity is 2D (all layers), returns (layer, dim) tuples.

    For mean-diff: use absolute value (selectivity in either direction)
    For AUROC: use |AUROC - 0.5| (deviation from chance)

    Args:
        selectivity: (D,) for single layer, or (L, D) for all layers
        k: Number of top neurons
        num_layers: Number of layers (for reshaping)
        hidden_size: Hidden dimension (for reshaping)

    Returns:
        List of (layer_idx, dim_idx) tuples, sorted by selectivity (desc)
    """
    if selectivity.ndim == 1:
        # Single layer
        scores = np.abs(selectivity)
        top_indices = np.argsort(scores)[::-1][:k]
        return [(0, int(idx)) for idx in top_indices]
    else:
        # All layers
        scores = np.abs(selectivity)
        flat_indices = np.argsort(scores.ravel())[::-1][:k]
        return [
            (int(idx // selectivity.shape[1]), int(idx % selectivity.shape[1]))
            for idx in flat_indices
        ]


def compute_all_layer_selectivity(
    hidden_states_dict: Dict[str, np.ndarray],
    target_category: str,
    method: str = "mean_diff",
) -> np.ndarray:
    """
    Compute selectivity across ALL layers.

    Returns:
        selectivity: (num_layers, hidden_size) array
    """
    first_key = list(hidden_states_dict.keys())[0]
    num_layers = hidden_states_dict[first_key].shape[1]

    results = []
    for layer_idx in range(num_layers):
        if method == "mean_diff":
            s = compute_selectivity_mean_diff(
                hidden_states_dict, target_category, layer=layer_idx
            )
        elif method == "auroc":
            s = compute_selectivity_auroc(
                hidden_states_dict, target_category, layer=layer_idx
            )
        else:
            raise ValueError(f"Unknown method: {method}")
        results.append(s)

    return np.stack(results, axis=0)  # (num_layers, hidden_size)


# ===================================================================
# Dual-metric analysis
# ===================================================================

def compute_dual_metric_overlap(
    hidden_states_dict: Dict[str, np.ndarray],
    target_category: str,
    layer: int = -1,
    top_k: int = 200,
) -> dict:
    """
    Compare top-k neurons from mean-diff vs. AUROC metrics.

    Key diagnostic:
    - High overlap -> high-activation dims are also high-discriminability
      (sparse control hypothesis)
    - Low overlap -> activation magnitude and discriminability dissociate
      (mixed selectivity / superposition)

    Returns:
        Dict with overlap stats
    """
    # Compute both selectivity metrics
    sel_mean = compute_selectivity_mean_diff(
        hidden_states_dict, target_category, layer
    )
    sel_auroc = compute_selectivity_auroc(
        hidden_states_dict, target_category, layer
    )

    # Top-k by each metric
    top_mean = set(np.argsort(np.abs(sel_mean))[::-1][:top_k])
    top_auroc = set(np.argsort(np.abs(sel_auroc - 0.5))[::-1][:top_k])

    overlap = top_mean & top_auroc
    overlap_fraction = len(overlap) / top_k

    return {
        "top_k": top_k,
        "overlap_count": len(overlap),
        "overlap_fraction": overlap_fraction,
        "interpretation": (
            "sparse_control" if overlap_fraction > 0.5
            else "mixed_selectivity" if overlap_fraction < 0.3
            else "intermediate"
        ),
    }


def compute_cross_category_overlap(
    hidden_states_dict: Dict[str, np.ndarray],
    layer: int = -1,
    top_k: int = 200,
    method: str = "auroc",
) -> Dict[Tuple[str, str], float]:
    """
    Compute overlap of top-k neurons between category pairs.

    Overlap < 30% -> different tasks use different dimensions (Phase 3 viable)
    Overlap > 50% -> high sharing, modularity analysis may not work

    Returns:
        Dict mapping (cat_i, cat_j) -> overlap fraction
    """
    categories = list(hidden_states_dict.keys())
    top_sets = {}

    for cat in categories:
        if method == "mean_diff":
            sel = compute_selectivity_mean_diff(hidden_states_dict, cat, layer)
            scores = np.abs(sel)
        elif method == "auroc":
            sel = compute_selectivity_auroc(hidden_states_dict, cat, layer)
            scores = np.abs(sel - 0.5)
        else:
            raise ValueError(f"Unknown method: {method}")

        top_sets[cat] = set(np.argsort(scores)[::-1][:top_k])

    results = {}
    for i, j in combinations(categories, 2):
        overlap = len(top_sets[i] & top_sets[j])
        results[(i, j)] = overlap / top_k

    return results


# ===================================================================
# Permutation test for selectivity significance
# ===================================================================

def permutation_test_selectivity(
    hidden_states_dict: Dict[str, np.ndarray],
    target_category: str,
    layer: int = -1,
    top_k: int = 200,
    n_permutations: int = 1000,
    method: str = "mean_diff",
    seed: int = 42,
) -> dict:
    """
    Test whether top-k selectivity exceeds null distribution.

    Null: shuffle category labels, recompute selectivity, take top-k mean.

    Returns:
        Dict with observed_mean, null_mean, null_std, p_value
    """
    rng = np.random.RandomState(seed)

    # Observed
    if method == "mean_diff":
        sel_obs = compute_selectivity_mean_diff(
            hidden_states_dict, target_category, layer
        )
        scores_obs = np.abs(sel_obs)
    else:
        sel_obs = compute_selectivity_auroc(
            hidden_states_dict, target_category, layer
        )
        scores_obs = np.abs(sel_obs - 0.5)

    top_k_mean_obs = np.sort(scores_obs)[::-1][:top_k].mean()

    # Build combined data for shuffling
    categories = list(hidden_states_dict.keys())
    all_H = np.concatenate(
        [hs[:, layer, :] for hs in hidden_states_dict.values()], axis=0
    )
    labels = []
    for cat in categories:
        labels.extend([cat] * len(hidden_states_dict[cat]))
    labels = np.array(labels)

    null_top_k_means = []
    for perm_i in range(n_permutations):
        # Shuffle labels
        perm_labels = rng.permutation(labels)

        # Rebuild dict
        perm_dict = {}
        for cat in categories:
            mask = perm_labels == cat
            perm_dict[cat] = all_H[mask][:, np.newaxis, :]  # Add layer dim back

        if method == "mean_diff":
            sel_perm = compute_selectivity_mean_diff(perm_dict, target_category, layer=0)
            scores_perm = np.abs(sel_perm)
        else:
            sel_perm = compute_selectivity_auroc(perm_dict, target_category, layer=0)
            scores_perm = np.abs(sel_perm - 0.5)

        null_top_k_means.append(np.sort(scores_perm)[::-1][:top_k].mean())

    null_top_k_means = np.array(null_top_k_means)
    p_value = (null_top_k_means >= top_k_mean_obs).mean()

    return {
        "observed_mean": float(top_k_mean_obs),
        "null_mean": float(null_top_k_means.mean()),
        "null_std": float(null_top_k_means.std()),
        "p_value": float(p_value),
        "significant": p_value < 0.001,
    }


# ===================================================================
# Run all Phase 2 analyses
# ===================================================================

def run_phase2(
    hidden_states_dict: Dict[str, np.ndarray],
    analysis_layer: int = -1,
    top_k: int = 200,
    n_permutations: int = 1000,
) -> dict:
    """
    Run complete Phase 2 analysis.

    Returns:
        Dict with all results + selected neuron sets for Phase 3
    """
    print("=" * 60)
    print("Phase 2: Functional Localization")
    print("=" * 60)

    categories = list(hidden_states_dict.keys())
    results = {}

    # Dual-metric overlap per category
    print("\n--- Dual-metric Overlap (mean-diff vs AUROC) ---")
    dual_overlap = {}
    for cat in categories:
        dual_overlap[cat] = compute_dual_metric_overlap(
            hidden_states_dict, cat, layer=analysis_layer, top_k=top_k
        )
        do = dual_overlap[cat]
        print(f"  {cat}: {do['overlap_count']}/{top_k} overlap "
              f"({do['overlap_fraction']:.2%}) -> {do['interpretation']}")
    results["dual_metric_overlap"] = dual_overlap

    # Cross-category overlap
    print("\n--- Cross-category Overlap ---")
    for method in ["mean_diff", "auroc"]:
        cross_overlap = compute_cross_category_overlap(
            hidden_states_dict, layer=analysis_layer,
            top_k=top_k, method=method,
        )
        print(f"  [{method}]")
        for pair, frac in cross_overlap.items():
            print(f"    {pair[0]} vs {pair[1]}: {frac:.2%}")
        results[f"cross_category_overlap_{method}"] = {
            str(k): v for k, v in cross_overlap.items()
        }

    # Permutation tests (can be slow - skip for debug)
    if n_permutations > 0:
        print(f"\n--- Permutation Tests (n={n_permutations}) ---")
        perm_results = {}
        for cat in categories:
            for method in ["mean_diff", "auroc"]:
                key = f"{cat}_{method}"
                perm_results[key] = permutation_test_selectivity(
                    hidden_states_dict, cat,
                    layer=analysis_layer, top_k=top_k,
                    n_permutations=n_permutations, method=method,
                )
                pr = perm_results[key]
                sig = "***" if pr["significant"] else "n.s."
                print(f"  {key}: observed={pr['observed_mean']:.4f}, "
                      f"null={pr['null_mean']:.4f}±{pr['null_std']:.4f}, "
                      f"p={pr['p_value']:.4f} {sig}")
        results["permutation_tests"] = perm_results

    # Select neuron sets for Phase 3 (using AUROC)
    print("\n--- Selected Neuron Sets (for Phase 3) ---")
    neuron_sets = {}
    for cat in categories:
        sel_auroc = compute_selectivity_auroc(
            hidden_states_dict, cat, layer=analysis_layer
        )
        top_dims = select_top_k_neurons(
            np.abs(sel_auroc - 0.5), k=top_k
        )
        neuron_sets[cat] = [dim for _, dim in top_dims]
        print(f"  {cat}: {len(neuron_sets[cat])} neurons selected")
    results["neuron_sets"] = neuron_sets

    return results
