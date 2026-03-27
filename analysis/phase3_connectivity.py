"""
Phase 3: Functional Connectivity

Builds co-activation correlation matrix from task-specific neurons
identified in Phase 2.

Nodes: task-specific neurons (dimensions) from Phase 2
Edges: Pearson correlation of activations across ALL samples (all categories)

Key decision: correlations computed across all categories concatenated,
capturing signal correlation (shared tuning) rather than noise correlation.
This is consistent with resting-state FC methodology (Bullmore & Sporns 2009).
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
    # Collect all unique neurons with their category labels
    neuron_labels = []
    neuron_dims = []
    seen = set()

    for cat, dims in neuron_sets.items():
        for d in dims:
            if d not in seen:
                neuron_labels.append((cat, d))
                neuron_dims.append(d)
                seen.add(d)
            # If a neuron appears in multiple categories, keep first label
            # but track this in metadata

    # Concatenate all samples
    all_H = np.concatenate(
        [hs[:, layer, :] for hs in hidden_states_dict.values()],
        axis=0,
    )  # (N_total, D)

    # Extract only selected dimensions
    activation_matrix = all_H[:, neuron_dims]  # (N_total, N_neurons)

    print(f"  Activation matrix: {activation_matrix.shape}")
    print(f"  Unique neurons: {len(neuron_dims)}")
    print(f"  Neurons per category: "
          + ", ".join(f"{cat}={len(dims)}" for cat, dims in neuron_sets.items()))

    # Count shared neurons (appearing in multiple category sets)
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

    Args:
        activation_matrix: (N_total, N_neurons)
        normalize: "zscore" to z-score normalize each neuron's activations first

    Returns:
        W: (N_neurons, N_neurons) correlation matrix
    """
    A = activation_matrix.copy()

    if normalize == "zscore":
        # Z-score each neuron (column)
        means = A.mean(axis=0, keepdims=True)
        stds = A.std(axis=0, keepdims=True)
        stds[stds < 1e-10] = 1.0  # Avoid division by zero
        A = (A - means) / stds

    # Pearson correlation = normalized dot product
    N = A.shape[0]
    W = (A.T @ A) / (N - 1)

    # Set diagonal to 0 (no self-connections)
    np.fill_diagonal(W, 0)

    return W


def get_category_labels(
    neuron_labels: List[Tuple[str, int]],
) -> np.ndarray:
    """Convert neuron labels to integer category labels for analysis."""
    categories = sorted(set(cat for cat, _ in neuron_labels))
    cat_to_idx = {cat: i for i, cat in enumerate(categories)}
    return np.array([cat_to_idx[cat] for cat, _ in neuron_labels]), categories


def compute_within_between_connectivity(
    W: np.ndarray,
    neuron_labels: List[Tuple[str, int]],
) -> Dict[str, float]:
    """
    Compute mean within-category vs. between-category connectivity.

    Higher within/between ratio indicates functional modularity.

    Returns:
        Dict with within_mean, between_mean, ratio
    """
    int_labels, categories = get_category_labels(neuron_labels)
    N = len(int_labels)

    within_vals = []
    between_vals = []

    for i in range(N):
        for j in range(i + 1, N):
            if int_labels[i] == int_labels[j]:
                within_vals.append(W[i, j])
            else:
                between_vals.append(W[i, j])

    within_mean = np.mean(within_vals) if within_vals else 0
    between_mean = np.mean(between_vals) if between_vals else 0

    return {
        "within_mean": float(within_mean),
        "between_mean": float(between_mean),
        "ratio": float(within_mean / (between_mean + 1e-10)),
        "n_within_pairs": len(within_vals),
        "n_between_pairs": len(between_vals),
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
    """
    Run complete Phase 3 analysis.

    Returns:
        Dict with connectivity matrix, labels, and summary stats
    """
    print("=" * 60)
    print("Phase 3: Functional Connectivity")
    print("=" * 60)

    # Build activation matrix
    print("\n--- Building Activation Matrix ---")
    activation_matrix, neuron_labels = build_activation_matrix(
        hidden_states_dict, neuron_sets, layer=analysis_layer
    )

    # Compute connectivity
    print("\n--- Computing Connectivity Matrix ---")
    W = compute_connectivity_matrix(activation_matrix, normalize=normalize)
    print(f"  W shape: {W.shape}")
    print(f"  W range: [{W.min():.4f}, {W.max():.4f}]")
    print(f"  W mean (abs): {np.abs(W).mean():.4f}")

    # Within vs. between
    print("\n--- Within vs. Between Category Connectivity ---")
    wb = compute_within_between_connectivity(W, neuron_labels)
    print(f"  Within-category mean:  {wb['within_mean']:.4f}")
    print(f"  Between-category mean: {wb['between_mean']:.4f}")
    print(f"  Ratio: {wb['ratio']:.2f}")

    results = {
        "connectivity_matrix": W,
        "neuron_labels": neuron_labels,
        "within_between": wb,
        "activation_matrix_shape": activation_matrix.shape,
    }

    return results
