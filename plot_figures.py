"""
Generate all figures for the paper.
Run from project root: python scripts/plot_paper_figures.py

Expects results in:
  outputs/results/Llama-3.1-8B_n500/
  outputs/results/Llama-3.1-8B_n500_random/

Outputs to: figures/
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.size'] = 11

# ===================================================================
# Config
# ===================================================================
TRAINED_DIR = "outputs/results/Llama-3.1-8B_n500"
RANDOM_DIR = "outputs/results/Llama-3.1-8B_n500_random"
OUTPUT_DIR = "figures"

CATEGORIES = ["language", "reasoning", "emotion", "tom"]
CAT_LABELS = ["Language", "Reasoning", "Emotion", "ToM"]
PAIR_KEYS = [
    "('language', 'reasoning')",
    "('language', 'emotion')",
    "('language', 'tom')",
    "('reasoning', 'emotion')",
    "('reasoning', 'tom')",
    "('emotion', 'tom')",
]
PAIR_LABELS = [
    "Lang–Reas", "Lang–Emo", "Lang–ToM",
    "Reas–Emo", "Reas–ToM", "Emo–ToM",
]

COLORS = {
    "language": "#2196F3",
    "reasoning": "#FF9800",
    "emotion": "#4CAF50",
    "tom": "#E91E63",
}

os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


# ===================================================================
# Figure 1: Per-layer selectivity (trained vs random)
# ===================================================================
def plot_per_layer_selectivity():
    trained_p2 = load_json(os.path.join(TRAINED_DIR, "phase2_localization.json"))
    random_p2 = load_json(os.path.join(RANDOM_DIR, "phase2_localization.json"))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)

    for ax, data, title in [
        (axes[0], trained_p2, "Trained (LLaMA-3.1-8B)"),
        (axes[1], random_p2, "Random init"),
    ]:
        per_layer = data.get("per_layer", {})
        for cat in CATEGORIES:
            if cat not in per_layer:
                continue
            stats = per_layer[cat]["per_layer"]
            layers = [s["layer"] for s in stats]
            mean_t = [s["mean_t"] for s in stats]
            ax.plot(layers, mean_t, label=CAT_LABELS[CATEGORIES.index(cat)],
                    color=COLORS[cat], linewidth=2, alpha=0.85)
        ax.set_xlabel("Layer")
        ax.set_title(title, fontsize=12)
        ax.legend(fontsize=9)

    axes[0].set_ylabel("Mean $t$-value (top 1% dims)")
    fig.suptitle("")  # no suptitle, clean
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "per_layer_selectivity.pdf"),
                dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(OUTPUT_DIR, "per_layer_selectivity.png"),
                dpi=300, bbox_inches="tight")
    plt.close()
    print("  Saved: per_layer_selectivity.pdf")


# ===================================================================
# Figure 2: CKA heatmap (trained vs random)
# ===================================================================
def plot_cka_heatmap():
    trained_p1 = load_json(os.path.join(TRAINED_DIR, "phase1_geometry.json"))
    random_p1 = load_json(os.path.join(RANDOM_DIR, "phase1_geometry.json"))

    def build_matrix(cka_dict):
        n = len(CATEGORIES)
        mat = np.eye(n)
        for key_str, val in cka_dict.items():
            # Parse key like "('language', 'reasoning')"
            for i, ci in enumerate(CATEGORIES):
                for j, cj in enumerate(CATEGORIES):
                    if ci in key_str and cj in key_str and i != j:
                        mat[i, j] = val
                        mat[j, i] = val
        return mat

    trained_cka = trained_p1["pairwise_cka"]
    random_cka = random_p1["pairwise_cka"]

    mat_t = build_matrix(trained_cka)
    mat_r = build_matrix(random_cka)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for ax, mat, title in [
        (axes[0], mat_t, "Trained (LLaMA-3.1-8B)"),
        (axes[1], mat_r, "Random init"),
    ]:
        im = ax.imshow(mat, cmap="RdBu_r", vmin=0, vmax=1, aspect="equal")
        ax.set_xticks(range(len(CAT_LABELS)))
        ax.set_yticks(range(len(CAT_LABELS)))
        ax.set_xticklabels(CAT_LABELS, rotation=45, ha="right", fontsize=10)
        ax.set_yticklabels(CAT_LABELS, fontsize=10)
        ax.set_title(title, fontsize=12)

        # Annotate
        for i in range(len(CAT_LABELS)):
            for j in range(len(CAT_LABELS)):
                val = mat[i, j]
                color = "white" if val > 0.6 or val < -0.3 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=9, color=color)

    fig.subplots_adjust(right=0.88)
    cbar_ax = fig.add_axes([0.90, 0.15, 0.02, 0.7])
    fig.colorbar(im, cax=cbar_ax, label="CKA")

    plt.savefig(os.path.join(OUTPUT_DIR, "cka_heatmap.pdf"),
                dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(OUTPUT_DIR, "cka_heatmap.png"),
                dpi=300, bbox_inches="tight")
    plt.close()
    print("  Saved: cka_heatmap.pdf")


# ===================================================================
# Figure 3: t-SNE (trained vs random)
# ===================================================================
def plot_tsne():
    trained_p1 = load_json(os.path.join(TRAINED_DIR, "phase1_geometry.json"))
    random_p1 = load_json(os.path.join(RANDOM_DIR, "phase1_geometry.json"))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, data, title in [
        (axes[0], trained_p1, "Trained (LLaMA-3.1-8B)"),
        (axes[1], random_p1, "Random init"),
    ]:
        if "tsne" not in data:
            ax.text(0.5, 0.5, "No t-SNE data", transform=ax.transAxes,
                    ha="center", va="center")
            ax.set_title(title)
            continue

        coords = np.array(data["tsne"]["coords"])
        labels = np.array(data["tsne"]["labels"])

        for cat in CATEGORIES:
            mask = labels == cat
            ax.scatter(coords[mask, 0], coords[mask, 1],
                      label=CAT_LABELS[CATEGORIES.index(cat)],
                      c=COLORS[cat], alpha=0.6, s=15, edgecolors="none")
        ax.set_xlabel("t-SNE 1")
        ax.set_title(title, fontsize=12)
        ax.legend(fontsize=9, markerscale=2)

    axes[0].set_ylabel("t-SNE 2")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "tsne.pdf"),
                dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(OUTPUT_DIR, "tsne.png"),
                dpi=300, bbox_inches="tight")
    plt.close()
    print("  Saved: tsne.pdf")


# ===================================================================
# Figure 4: CKA layer evolution (trained vs random)
# ===================================================================
def plot_cka_layer_evolution():
    trained_p1 = load_json(os.path.join(TRAINED_DIR, "phase1_geometry.json"))
    random_p1 = load_json(os.path.join(RANDOM_DIR, "phase1_geometry.json"))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)

    pair_colors = plt.cm.tab10(np.linspace(0, 1, len(PAIR_KEYS)))

    for ax, data, title in [
        (axes[0], trained_p1, "Trained (LLaMA-3.1-8B)"),
        (axes[1], random_p1, "Random init"),
    ]:
        evo = data.get("layer_evolution_cka", {})
        for idx, (key, label) in enumerate(zip(PAIR_KEYS, PAIR_LABELS)):
            if key in evo:
                curve = np.array(evo[key])
                layers = np.arange(len(curve))
                ax.plot(layers, curve, label=label,
                       color=pair_colors[idx], linewidth=1.8, alpha=0.85)
        ax.set_xlabel("Layer")
        ax.set_title(title, fontsize=12)
        ax.legend(fontsize=8, loc="upper right")

    axes[0].set_ylabel("CKA")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "cka_layer_evolution.pdf"),
                dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(OUTPUT_DIR, "cka_layer_evolution.png"),
                dpi=300, bbox_inches="tight")
    plt.close()
    print("  Saved: cka_layer_evolution.pdf")


# ===================================================================
# Figure 5 (appendix): Compactness bar chart (trained vs random)
# ===================================================================
def plot_compactness():
    trained_p1 = load_json(os.path.join(TRAINED_DIR, "phase1_geometry.json"))
    random_p1 = load_json(os.path.join(RANDOM_DIR, "phase1_geometry.json"))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)

    for ax, data, title in [
        (axes[0], trained_p1, "Trained (LLaMA-3.1-8B)"),
        (axes[1], random_p1, "Random init"),
    ]:
        comp = data["compactness"]
        vals = []
        for cat in CATEGORIES:
            v = comp[cat]
            vals.append(v["mean"] if isinstance(v, dict) else v)
        bars = ax.bar(CAT_LABELS, vals,
                     color=[COLORS[c] for c in CATEGORIES], alpha=0.8)
        ax.set_ylim(0, 1.05)
        ax.set_title(title, fontsize=12)

    axes[0].set_ylabel("Compactness (cosine to centroid)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "compactness.pdf"),
                dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(OUTPUT_DIR, "compactness.png"),
                dpi=300, bbox_inches="tight")
    plt.close()
    print("  Saved: compactness.pdf")


# ===================================================================
# Figure 6 (appendix): Connectivity matrix (trained only)
# ===================================================================
def plot_connectivity():
    trained_p3 = load_json(os.path.join(TRAINED_DIR, "phase3_connectivity.json"))
    W_path = os.path.join(TRAINED_DIR, "connectivity_matrix.npy")

    if not os.path.exists(W_path):
        print("  [SKIP] connectivity_matrix.npy not found")
        return

    W = np.load(W_path)
    neuron_labels = trained_p3["neuron_labels"]

    # Sort by category
    cat_order = {c: i for i, c in enumerate(CATEGORIES)}
    indexed = [(cat_order.get(nl[0], 99), i, nl) for i, nl in enumerate(neuron_labels)]
    indexed.sort()
    sort_idx = [x[1] for x in indexed]

    W_sorted = W[np.ix_(sort_idx, sort_idx)]

    # Find boundaries
    sorted_cats = [neuron_labels[i][0] for i in sort_idx]
    boundaries = [0]
    for i in range(1, len(sorted_cats)):
        if sorted_cats[i] != sorted_cats[i-1]:
            boundaries.append(i)
    boundaries.append(len(sorted_cats))

    fig, ax = plt.subplots(figsize=(7, 6))
    vmax = np.percentile(np.abs(W_sorted), 95)
    im = ax.imshow(W_sorted, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="equal")

    for b in boundaries[1:-1]:
        ax.axhline(y=b - 0.5, color="black", linewidth=0.8)
        ax.axvline(x=b - 0.5, color="black", linewidth=0.8)

    # Label
    for i in range(len(boundaries) - 1):
        mid = (boundaries[i] + boundaries[i+1]) / 2
        cat_name = sorted_cats[boundaries[i]]
        label = CAT_LABELS[CATEGORIES.index(cat_name)] if cat_name in CATEGORIES else cat_name
        ax.text(-0.02, mid / len(sort_idx), label, transform=ax.transAxes,
                fontsize=9, ha="right", va="center")

    ax.set_xticks([])
    ax.set_yticks([])
    plt.colorbar(im, label="Correlation", shrink=0.8)
    ax.set_title("Functional Connectivity (LLaMA-3.1-8B)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "connectivity.pdf"),
                dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(OUTPUT_DIR, "connectivity.png"),
                dpi=300, bbox_inches="tight")
    plt.close()
    print("  Saved: connectivity.pdf")


# ===================================================================
# Main
# ===================================================================
if __name__ == "__main__":
    print("Generating paper figures...")
    print(f"  Trained: {TRAINED_DIR}")
    print(f"  Random:  {RANDOM_DIR}")
    print(f"  Output:  {OUTPUT_DIR}")
    print()

    # Check data exists
    for d in [TRAINED_DIR, RANDOM_DIR]:
        if not os.path.exists(d):
            print(f"  [ERROR] Directory not found: {d}")
            print(f"  Run the pipeline first, then re-run this script.")
            exit(1)

    plot_per_layer_selectivity()
    plot_cka_heatmap()
    plot_tsne()
    plot_cka_layer_evolution()
    plot_compactness()
    plot_connectivity()

    print()
    print("All figures saved to:", OUTPUT_DIR)
    print()
    print("Files for paper:")
    print("  figures/per_layer_selectivity.pdf  -> Figure 1")
    print("  figures/cka_heatmap.pdf            -> Figure 2")
    print("  figures/tsne.pdf                   -> Figure 3")
    print("  figures/cka_layer_evolution.pdf     -> Figure 4")
    print("  figures/compactness.pdf            -> (appendix or inline)")
    print("  figures/connectivity.pdf           -> (appendix or inline)")