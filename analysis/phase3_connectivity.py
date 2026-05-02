"""
Phase 3: Functional Connectivity

Builds co-activation correlation matrix from task-specific neurons
identified in Phase 2.

Nodes: task-specific neurons (dimensions) from Phase 2
Edges: Pearson correlation of activations across ALL samples (all categories)

[FIX-ABS-CORR 2025-04] within/between connectivity statistics are now
computed on |Pearson correlation| instead of signed correlation.

Rationale: with abs-t selection (the Phase 2 fix), each network's selected
neurons contain both target-preferring (positive t) and control-preferring
(negative t) dimensions. These two sub-groups carry the SAME signal but in
opposite directions, producing anti-correlated activation patterns.
Under signed Pearson correlation, they cancel each other out in the
within-category mean. Under |correlation|, they correctly contribute as
"functionally connected" edges.

The raw W matrix keeps signed correlation (for diagnostic inspection);
only the summary statistic uses |W|. Phase 4's graph construction also
uses |W| (see phase4_topology.py).

Consistent with brain network literature: |correlation| is standard for
functional connectivity when dealing with bidirectionally-coded signals
(Rubinov & Sporns 2011).
"""

import numpy as np
from typing import Dict, List, Tuple, Optional


def build_activation_matrix(
    hidden_states_dict: Dict[str, np.ndarray],
    neuron_sets: Dict[str, List[int]],
    layer: int = -1,
) -> Tuple[np.ndarray, List[Tuple[str, int]]]:
    """
    Build activation matrix for selected neurons across all samples.

    Concatenates all categories' samples (cross-category correlation).

    Args:
        hidden_states_dict: Dict[str, ndarray (N, L, D)]
        neuron_sets: Dict[str, List[int]] — selected dimension indices per category
        layer: Which layer to extract from

    Returns:
        activation_matrix: (N_total, N_neurons) — rows=samples, cols=neurons
        neuron_labels: List of (category, dim_index) for each column
    """
    neuron_labels = []
    neuron_dims = []
    seen = set()

    for cat, dims in neuron_sets.items():
        for d in dims:
            if d not in seen:
                neuron_labels.append((cat, d))
                neuron_dims.append(d)
                seen.add(d)

    all_H = np.concatenate(
        [hs[:, layer, :] for hs in hidden_states_dict.values()],
        axis=0,
    )
    activation_matrix = all_H[:, neuron_dims]

    print(f"  Activation matrix: {activation_matrix.shape}")
    print(f"  Unique neurons: {len(neuron_dims)}")
    print(f"  Neurons per category: "
          + ", ".join(f"{cat}={len(dims)}" for cat, dims in neuron_sets.items()))

    all_dims_with_cats = []
    for cat, dims in neuron_sets.items():
        for d in dims:
            all_dims_with_cats.append((d, cat))
    dim_counts = {}
    for d, cat in all_dims_with_cats:
        dim_counts.setdefault(d, set()).add(cat)
    multi_label = sum(1 for d, cats in dim_counts.items() if len(cats) > 1)
    print(f"  Multi-category neurons: {multi_label}/{len(neuron_dims)}")

    return activation_matrix, neuron_labels


def compute_connectivity_matrix(
    activation_matrix: np.ndarray,
    normalize: str = "zscore",
) -> np.ndarray:
    """
    Compute pairwise Pearson correlation between neurons.

    Returns a SIGNED correlation matrix (kept for diagnostic purposes).
    Downstream stats and graph construction use |W|.
    """
    A = activation_matrix.copy()

    if normalize == "zscore":
        means = A.mean(axis=0, keepdims=True)
        stds = A.std(axis=0, keepdims=True)
        stds[stds < 1e-10] = 1.0
        A = (A - means) / stds

    N = A.shape[0]
    W = (A.T @ A) / (N - 1)
    np.fill_diagonal(W, 0)
    return W


def get_category_labels(
    neuron_labels: List[Tuple[str, int]],
) -> Tuple[np.ndarray, List[str]]:
    categories = sorted(set(cat for cat, _ in neuron_labels))
    cat_to_idx = {cat: i for i, cat in enumerate(categories)}
    return np.array([cat_to_idx[cat] for cat, _ in neuron_labels]), categories


def compute_within_between_connectivity(
    W: np.ndarray,
    neuron_labels: List[Tuple[str, int]],
) -> Dict[str, float]:
    """
    Mean within-category vs between-category connectivity.

    [FIX-ABS-CORR 2025-04] Uses |W| so that target-preferring and
    control-preferring neurons of the same domain — which anti-correlate
    under signed Pearson — correctly count as connected.

    Also reports signed versions for transparency.
    """
    int_labels, _ = get_category_labels(neuron_labels)
    N = len(int_labels)
    W_abs = np.abs(W)

    within_abs, between_abs = [], []
    within_signed, between_signed = [], []

    for i in range(N):
        for j in range(i + 1, N):
            if int_labels[i] == int_labels[j]:
                within_abs.append(W_abs[i, j])
                within_signed.append(W[i, j])
            else:
                between_abs.append(W_abs[i, j])
                between_signed.append(W[i, j])

    def _safe_mean(xs):
        return float(np.mean(xs)) if xs else 0.0

    within_mean_abs     = _safe_mean(within_abs)
    between_mean_abs    = _safe_mean(between_abs)
    within_mean_signed  = _safe_mean(within_signed)
    between_mean_signed = _safe_mean(between_signed)

    return {
        # primary (|correlation|, the fix)
        "within_mean":  within_mean_abs,
        "between_mean": between_mean_abs,
        "ratio":        float(within_mean_abs / (between_mean_abs + 1e-10)),
        # legacy (signed correlation) kept for comparison
        "within_mean_signed":  within_mean_signed,
        "between_mean_signed": between_mean_signed,
        "ratio_signed":        float(within_mean_signed / (between_mean_signed + 1e-10)),
        "n_within_pairs":  len(within_abs),
        "n_between_pairs": len(between_abs),
    }


# ===================================================================
# Run Phase 3
# ===================================================================

def run_phase3(
    hidden_states_dict: Dict[str, np.ndarray],
    neuron_sets: Dict[str, List[int]],
    analysis_layer: int = -1,
    normalize: str = "zscore",
) -> dict:
    print("=" * 60)
    print("Phase 3: Functional Connectivity")
    print("=" * 60)

    print("\n--- Building Activation Matrix ---")
    activation_matrix, neuron_labels = build_activation_matrix(
        hidden_states_dict, neuron_sets, layer=analysis_layer
    )

    print("\n--- Computing Connectivity Matrix ---")
    W = compute_connectivity_matrix(activation_matrix, normalize=normalize)
    print(f"  W shape: {W.shape}")
    print(f"  W range: [{W.min():.4f}, {W.max():.4f}]")
    print(f"  W mean (abs): {np.abs(W).mean():.4f}")

    print("\n--- Within vs. Between Category Connectivity ---")
    wb = compute_within_between_connectivity(W, neuron_labels)
    print(f"  Within  (|corr|): {wb['within_mean']:.4f}   "
          f"(signed: {wb['within_mean_signed']:+.4f})")
    print(f"  Between (|corr|): {wb['between_mean']:.4f}   "
          f"(signed: {wb['between_mean_signed']:+.4f})")
    print(f"  Ratio   (|corr|): {wb['ratio']:.2f}         "
          f"(signed: {wb['ratio_signed']:+.2f})")

    return {
        "connectivity_matrix": W,
        "neuron_labels": neuron_labels,
        "within_between": wb,
        "activation_matrix_shape": activation_matrix.shape,
    }