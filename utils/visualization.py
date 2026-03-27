"""
Visualization utilities for all phases.

Generates publication-ready figures.
Requires: pip install matplotlib seaborn
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path


def plot_compactness(
    compactness: Dict[str, float],
    save_path: Optional[str] = None,
):
    """Bar plot of intra-task compactness scores."""
    import matplotlib.pyplot as plt

    cats = list(compactness.keys())
    vals = [compactness[c]["mean"] if isinstance(compactness[c], dict) else compactness[c] for c in cats]
    colors = ["#2196F3", "#FF9800", "#4CAF50", "#E91E63"]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(cats, vals, color=colors[:len(cats)], alpha=0.8)

    first_val = compactness[cats[0]]
    if isinstance(first_val, dict) and "ci_lower" in first_val:
        ci_lo = [vals[i] - compactness[c]["ci_lower"] for i, c in enumerate(cats)]
        ci_hi = [compactness[c]["ci_upper"] - vals[i] for i, c in enumerate(cats)]
        ax.errorbar(cats, vals, yerr=[ci_lo, ci_hi], fmt="none", ecolor="black", capsize=4)

    ax.axhline(y=0.8, color="gray", linestyle="--", alpha=0.5, label="Threshold (0.8)")
    ax.set_ylabel("Compactness (cosine to centroid)")
    ax.set_title("Intra-task Compactness")
    ax.set_ylim(0, 1.05)
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_pairwise_similarity_matrix(
    pairwise: Dict[Tuple[str, str], float],
    categories: List[str],
    title: str = "Pairwise Cosine Similarity",
    save_path: Optional[str] = None,
):
    """Heatmap of pairwise cosine similarities."""
    import matplotlib.pyplot as plt
    import matplotlib

    n = len(categories)
    matrix = np.zeros((n, n))
    np.fill_diagonal(matrix, 1.0)

    for (i_name, j_name), val in pairwise.items():
        if i_name in categories and j_name in categories:
            i = categories.index(i_name)
            j = categories.index(j_name)
            matrix[i, j] = val
            matrix[j, i] = val

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(categories, rotation=45, ha="right")
    ax.set_yticklabels(categories)

    # Add text annotations
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center",
                    fontsize=10, color="black" if abs(matrix[i,j]) < 0.5 else "white")

    plt.colorbar(im, label="Cosine Similarity")
    ax.set_title(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_layer_evolution(
    layer_evo: Dict[Tuple[str, str], np.ndarray],
    title: str = "Layer-wise Evolution of Functional Separation",
    ylabel: str = "Cosine Similarity (centroid diff)",
    save_path: Optional[str] = None,
):
    """Line plot of pairwise similarity across layers."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))

    for pair, curve in layer_evo.items():
        if isinstance(pair, str):
            label = pair
        else:
            label = f"{pair[0]} vs {pair[1]}"
        layers = np.arange(len(curve))
        ax.plot(layers, curve, label=label, linewidth=2, alpha=0.8)

    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.3)
    ax.set_xlabel("Layer")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_principal_angles(
    principal_angles: Dict[Tuple[str, str], np.ndarray],
    save_path: Optional[str] = None,
):
    """Distribution of principal angles between subspace pairs."""
    import matplotlib.pyplot as plt

    n_pairs = len(principal_angles)
    fig, axes = plt.subplots(1, n_pairs, figsize=(4 * n_pairs, 4))
    if n_pairs == 1:
        axes = [axes]

    for ax, (pair, angles) in zip(axes, principal_angles.items()):
        angles_deg = np.degrees(angles) if not isinstance(angles, list) else np.degrees(angles)
        ax.hist(angles_deg, bins=20, alpha=0.7, color="#2196F3", edgecolor="white")
        ax.axvline(x=90, color="red", linestyle="--", alpha=0.5, label="Orthogonal (90°)")
        if isinstance(pair, str):
            ax.set_title(pair, fontsize=10)
        else:
            ax.set_title(f"{pair[0]} vs {pair[1]}", fontsize=10)
        ax.set_xlabel("Principal Angle (°)")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)

    plt.suptitle("Step 2c: Principal Angles Between Subspaces", fontsize=12)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_connectivity_matrix(
    W: np.ndarray,
    neuron_labels: List[Tuple[str, int]],
    save_path: Optional[str] = None,
):
    """Heatmap of functional connectivity matrix, sorted by category."""
    import matplotlib.pyplot as plt

    # Sort by category
    categories = sorted(set(cat for cat, _ in neuron_labels))
    sort_idx = []
    boundaries = [0]
    for cat in categories:
        cat_indices = [i for i, (c, _) in enumerate(neuron_labels) if c == cat]
        sort_idx.extend(cat_indices)
        boundaries.append(len(sort_idx))

    W_sorted = W[np.ix_(sort_idx, sort_idx)]

    fig, ax = plt.subplots(figsize=(8, 7))
    vmax = np.percentile(np.abs(W_sorted), 95)
    im = ax.imshow(W_sorted, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="equal")

    # Draw category boundaries
    for b in boundaries[1:-1]:
        ax.axhline(y=b - 0.5, color="black", linewidth=1)
        ax.axvline(x=b - 0.5, color="black", linewidth=1)

    # Label categories
    for i, cat in enumerate(categories):
        mid = (boundaries[i] + boundaries[i + 1]) / 2
        ax.text(-0.02, mid / len(sort_idx), cat, transform=ax.transAxes,
                fontsize=9, ha="right", va="center")

    plt.colorbar(im, label="Correlation")
    ax.set_title("Phase 3: Functional Connectivity Matrix")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_brain_likeness_summary(
    brain_likeness: dict,
    save_path: Optional[str] = None,
):
    """Radar/bar chart of brain-likeness component scores."""
    import matplotlib.pyplot as plt

    scores = brain_likeness["component_scores"]
    composite = brain_likeness["composite_score"]

    cats = list(scores.keys())
    vals = [scores[c] for c in cats]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(cats, vals, color=["#2196F3", "#FF9800", "#4CAF50"][:len(cats)],
                  alpha=0.8)
    ax.axhline(y=composite, color="red", linestyle="--", linewidth=2,
               label=f"Composite = {composite:.3f}")
    ax.set_ylabel("Score")
    ax.set_title("Phase 4: Brain-Likeness Score")
    ax.set_ylim(0, 1.05)
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_tsne(
    coords: np.ndarray,
    labels: np.ndarray,
    categories: List[str],
    save_path: Optional[str] = None,
):
    """Scatter plot of t-SNE 2D embedding, colored by category."""
    import matplotlib.pyplot as plt

    colors = {"language": "#2196F3", "reasoning": "#FF9800", "emotion": "#4CAF50", "tom": "#E91E63"}

    fig, ax = plt.subplots(figsize=(8, 6))
    for cat in categories:
        mask = labels == cat
        c = colors.get(cat, "#999999")
        ax.scatter(coords[mask, 0], coords[mask, 1], label=cat, c=c, alpha=0.7, s=30)
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.set_title("t-SNE of Last-Layer Hidden States")
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()