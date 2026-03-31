#!/usr/bin/env python3
"""
Visualization for D3 Causal Validation Results.

Generates publication-quality figures:
  Fig A: Ablation sweep curves (Exp 1) — 4 panels, one per ablated domain
  Fig B: 4×4 cross-domain matrix heatmap (Exp 2)
  Fig C: Layer-specific causal tracing heatmap (Exp 3)
  Fig D: Steering effect curves (Exp 5)
  Fig E: Probe vs t-test convergent validity (Exp 6)
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
from typing import Dict

# Style
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

DOMAIN_COLORS = {
    "language": "#1f77b4",
    "reasoning": "#ff7f0e",
    "emotion": "#2ca02c",
    "tom": "#d62728",
}

DOMAIN_LABELS = {
    "language": "Language",
    "reasoning": "Reasoning (MD)",
    "emotion": "Emotion",
    "tom": "ToM",
}


def plot_sweep_curves(exp1_results: Dict, save_dir: str):
    """
    Fig A: Ablation sweep curves.

    For each ablated domain, plot loss increase vs k for:
      - Domain-specific dims (solid line)
      - Random dims (shaded band: mean ± 95% CI)
      - Anti-selective dims (dashed line)

    One panel per ablated domain, tested on the same domain.
    """
    categories = ["language", "reasoning", "emotion", "tom"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    for idx, ablate_domain in enumerate(categories):
        ax = axes[idx]
        if ablate_domain not in exp1_results:
            ax.set_visible(False)
            continue

        data = exp1_results[ablate_domain]
        baseline = data.get("baseline", {})

        k_vals = []
        specific_drops = []
        anti_drops = []
        random_means = []
        random_lows = []
        random_highs = []

        for key in sorted(data.keys()):
            if not key.startswith("k_"):
                continue
            k = int(key.split("_")[1])
            entry = data[key]
            k_vals.append(k)

            bl = baseline.get(ablate_domain, {}).get("loss", 0)

            # Domain-specific
            sp = entry.get("domain_specific", {}).get(ablate_domain, {}).get("loss", bl)
            specific_drops.append(sp - bl)

            # Anti-selective
            anti = entry.get("anti_selective", {}).get(ablate_domain, {}).get("loss", bl)
            anti_drops.append(anti - bl)

            # Random
            rand_runs = entry.get("random_runs", [])
            rand_drops = [r.get(ablate_domain, {}).get("loss", bl) - bl for r in rand_runs if ablate_domain in r]
            if rand_drops:
                random_means.append(np.mean(rand_drops))
                random_lows.append(np.percentile(rand_drops, 2.5))
                random_highs.append(np.percentile(rand_drops, 97.5))
            else:
                random_means.append(0)
                random_lows.append(0)
                random_highs.append(0)

        if not k_vals:
            ax.set_visible(False)
            continue

        color = DOMAIN_COLORS[ablate_domain]

        ax.plot(k_vals, specific_drops, 'o-', color=color, linewidth=2,
                label="Domain-specific", markersize=4)
        ax.plot(k_vals, anti_drops, 's--', color=color, alpha=0.5, linewidth=1.5,
                label="Anti-selective", markersize=3)

        ax.fill_between(k_vals, random_lows, random_highs,
                       color="gray", alpha=0.2, label="Random (95% CI)")
        ax.plot(k_vals, random_means, '-', color="gray", linewidth=1,
                label="Random mean")

        ax.set_xscale("log")
        ax.set_xlabel("k (dims ablated)")
        ax.set_ylabel("Δ Loss (ablated − baseline)")
        ax.set_title(f"Ablate {DOMAIN_LABELS[ablate_domain]} → Test {DOMAIN_LABELS[ablate_domain]}")
        ax.legend(fontsize=8)
        ax.axhline(y=0, color="black", linewidth=0.5, linestyle=":")

    plt.suptitle("Experiment 1: Ablation Sweep Curves", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "exp1_sweep_curves.png"))
    plt.savefig(os.path.join(save_dir, "exp1_sweep_curves.pdf"))
    plt.close()
    print(f"  Saved: exp1_sweep_curves.png/pdf")


def plot_cross_domain_matrix(exp2_results: Dict, save_dir: str):
    """
    Fig B: 4×4 cross-domain ablation matrix heatmap.

    Rows = ablated domain, Columns = test domain.
    Color = loss increase. Stars for p < 0.05.
    """
    categories = ["language", "reasoning", "emotion", "tom"]
    matrix_data = exp2_results.get("matrix", {})

    mat = np.zeros((4, 4))
    pvals = np.ones((4, 4))

    for i, ad in enumerate(categories):
        for j, td in enumerate(categories):
            cell = matrix_data.get(ad, {}).get(td, {})
            mat[i, j] = cell.get("loss_increase", 0)
            pvals[i, j] = cell.get("p_value", 1.0)

    fig, ax = plt.subplots(figsize=(7, 6))

    # Use diverging colormap centered at 0
    vmax = max(abs(mat.min()), abs(mat.max())) * 1.1
    im = ax.imshow(mat, cmap="RdYlBu_r", vmin=-vmax * 0.1, vmax=vmax,
                   aspect="equal")

    # Annotate with values and significance stars
    for i in range(4):
        for j in range(4):
            val = mat[i, j]
            p = pvals[i, j]
            star = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
            text_color = "white" if abs(val) > vmax * 0.6 else "black"
            ax.text(j, i, f"{val:+.3f}\n{star}", ha="center", va="center",
                   fontsize=10, color=text_color, fontweight="bold" if i == j else "normal")

    labels = [DOMAIN_LABELS[c] for c in categories]
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticks(range(4))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Test Domain")
    ax.set_ylabel("Ablated Domain")
    ax.set_title("Experiment 2: Cross-Domain Ablation Matrix\n(Loss Increase, * p<0.05)")

    plt.colorbar(im, ax=ax, label="Δ Loss", shrink=0.8)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "exp2_matrix.png"))
    plt.savefig(os.path.join(save_dir, "exp2_matrix.pdf"))
    plt.close()
    print(f"  Saved: exp2_matrix.png/pdf")


def plot_layer_tracing(exp3_results: Dict, save_dir: str):
    """
    Fig C: Layer-specific causal tracing heatmap.

    X = layer, Y = ablated domain. Color = Δloss on same domain.
    """
    categories = ["language", "reasoning", "emotion", "tom"]

    # Find number of layers
    max_layer = 0
    for cat in categories:
        if cat in exp3_results:
            layers = exp3_results[cat].get("layer_effects", {})
            if layers:
                max_layer = max(max_layer, max(int(l) for l in layers.keys()))

    if max_layer == 0:
        print("  [SKIP] No layer tracing data")
        return

    num_layers = max_layer + 1
    mat = np.zeros((4, num_layers))

    for i, cat in enumerate(categories):
        if cat not in exp3_results:
            continue
        layers = exp3_results[cat].get("layer_effects", {})
        for layer_str, effects in layers.items():
            layer = int(layer_str)
            mat[i, layer] = effects.get(cat, 0)  # Same-domain effect

    fig, ax = plt.subplots(figsize=(14, 4))
    vmax = max(abs(mat.min()), abs(mat.max())) * 1.1
    im = ax.imshow(mat, cmap="Reds", aspect="auto", vmin=0, vmax=vmax)

    labels = [DOMAIN_LABELS[c] for c in categories]
    ax.set_yticks(range(4))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Layer")
    ax.set_title("Experiment 3: Layer-Specific Causal Tracing\n(Δ Loss when ablating domain dims at each layer)")

    plt.colorbar(im, ax=ax, label="Δ Loss", shrink=0.8)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "exp3_layer_tracing.png"))
    plt.savefig(os.path.join(save_dir, "exp3_layer_tracing.pdf"))
    plt.close()
    print(f"  Saved: exp3_layer_tracing.png/pdf")


def plot_steering(exp5_results: Dict, save_dir: str):
    """
    Fig D: Steering effect curves.

    For each steering domain, plot loss vs α for same-domain and other domains.
    """
    categories = ["language", "reasoning", "emotion", "tom"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    for idx, steer_domain in enumerate(categories):
        ax = axes[idx]
        if steer_domain not in exp5_results:
            ax.set_visible(False)
            continue

        alpha_data = exp5_results[steer_domain]
        alphas = sorted([float(a) for a in alpha_data.keys()])

        for td in categories:
            losses = []
            for a in alphas:
                loss = alpha_data.get(str(a), alpha_data.get(a, {})).get(td, None)
                if loss is None:
                    loss = alpha_data.get(str(a), alpha_data.get(float(a), {})).get(td, 0)
                losses.append(loss)

            style = "-o" if td == steer_domain else "--"
            lw = 2 if td == steer_domain else 1
            ax.plot(alphas, losses, style, color=DOMAIN_COLORS[td],
                   label=DOMAIN_LABELS[td], linewidth=lw, markersize=3)

        ax.axvline(x=0, color="gray", linewidth=0.5, linestyle=":")
        ax.set_xlabel("α (steering strength)")
        ax.set_ylabel("Loss")
        ax.set_title(f"Steer with {DOMAIN_LABELS[steer_domain]} direction")
        ax.legend(fontsize=8)

    plt.suptitle("Experiment 5: Representation Steering", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "exp5_steering.png"))
    plt.savefig(os.path.join(save_dir, "exp5_steering.pdf"))
    plt.close()
    print(f"  Saved: exp5_steering.png/pdf")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Plot causal validation results")
    parser.add_argument("--results-dir", type=str, required=True)
    parser.add_argument("--figures-dir", type=str, default=None)
    args = parser.parse_args()

    causal_dir = os.path.join(args.results_dir, "causal_validation")
    figures_dir = args.figures_dir or os.path.join(
        args.results_dir.replace("results", "figures"), "causal_validation"
    )
    os.makedirs(figures_dir, exist_ok=True)

    print("Plotting causal validation figures...")
    print(f"  Results: {causal_dir}")
    print(f"  Figures: {figures_dir}")

    # Exp 1
    path = os.path.join(causal_dir, "exp1_sweep.json")
    if os.path.exists(path):
        with open(path) as f:
            plot_sweep_curves(json.load(f), figures_dir)

    # Exp 2
    path = os.path.join(causal_dir, "exp2_matrix.json")
    if os.path.exists(path):
        with open(path) as f:
            plot_cross_domain_matrix(json.load(f), figures_dir)

    # Exp 3
    path = os.path.join(causal_dir, "exp3_layer_tracing.json")
    if os.path.exists(path):
        with open(path) as f:
            plot_layer_tracing(json.load(f), figures_dir)

    # Exp 5
    path = os.path.join(causal_dir, "exp5_steering.json")
    if os.path.exists(path):
        with open(path) as f:
            plot_steering(json.load(f), figures_dir)

    print(f"\n  All figures saved to: {figures_dir}/")


if __name__ == "__main__":
    main()