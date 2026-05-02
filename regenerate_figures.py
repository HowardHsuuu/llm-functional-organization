#!/usr/bin/env python3
"""
Regenerate all paper figures from abs-fix run outputs.

Reads:
  outputs/results{_absfix}/{model_tag}/phase1_geometry.json
  outputs/results{_absfix}/{model_tag}/phase2_localization.json
  outputs/results{_absfix}/{model_tag}/causal_validation/exp1_sweep.json
  outputs/results{_absfix}/{model_tag}/causal_validation/exp5_steering.json
  outputs/results{_absfix}/{model_tag}/causal_validation/cross_task_matrix.json
  outputs/hidden_states{_absfix}/{model_tag}/*_hidden_states.npy  (for t-SNE)

Writes PNG + PDF to outputs/figures{_absfix}/{model_tag}/.

Figures produced:
  fig1_per_layer_selectivity.{png,pdf}    — main paper Figure 1
  fig2_cka_heatmap.{png,pdf}              — main paper Figure 2
  fig3_tsne.{png,pdf}                     — main paper Figure 3
  fig4_cka_layer_evolution.{png,pdf}      — main paper Figure 4
  fig5_ablation_sweep.{png,pdf}           — main paper Figure 5 (new in v2)
  fig6_steering.{png,pdf}                 — main paper Figure 6 (new in v2)
  fig7_cross_task_matrix.{png,pdf}        — main paper Figure 7 (new, Jamaa response)

Usage:
  # One model
  python regenerate_figures.py --results-dir outputs/results_absfix/Llama-3.1-8B_n500 \\
      --random-results-dir outputs/results_absfix/Llama-3.1-8B_n500_random \\
      --hidden-states-dir outputs/hidden_states_absfix/Llama-3.1-8B_n500 \\
      --random-hidden-states-dir outputs/hidden_states_absfix/Llama-3.1-8B_n500_random \\
      --figures-dir outputs/figures_absfix/Llama-3.1-8B_n500

  # All models
  for m in Llama-3.2-1B Llama-3.1-8B Llama-3.1-8B-Instruct Qwen2.5-7B; do
    python regenerate_figures.py \\
      --results-dir outputs/results_absfix/${m}_n500 \\
      --random-results-dir outputs/results_absfix/${m}_n500_random \\
      --hidden-states-dir outputs/hidden_states_absfix/${m}_n500 \\
      --random-hidden-states-dir outputs/hidden_states_absfix/${m}_n500_random \\
      --figures-dir outputs/figures_absfix/${m}_n500
  done
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


DOMAINS = ["language", "reasoning", "emotion", "tom"]

DOMAIN_COLORS = {
    "language":  "#1f77b4",
    "reasoning": "#ff7f0e",
    "emotion":   "#2ca02c",
    "tom":       "#d62728",
}

DOMAIN_LABELS = {
    "language":  "Language",
    "reasoning": "Reasoning",
    "emotion":   "Emotion",
    "tom":       "ToM",
}

# Common style
plt.rcParams.update({
    "font.size":       11,
    "axes.labelsize":  12,
    "axes.titlesize":  13,
    "legend.fontsize": 9,
    "figure.dpi":      150,
    "savefig.dpi":     300,
    "savefig.bbox":    "tight",
})


def save_both(fig, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png")
    fig.savefig(out_dir / f"{stem}.pdf")
    plt.close(fig)
    print(f"  saved {stem}.png/pdf")


def try_load_json(path: Path) -> Optional[Dict]:
    if path.exists():
        with open(path) as f:
            return json.load(f)
    print(f"  [warn] missing {path}")
    return None


# ============================================================
# Figure 1: Per-layer selectivity profiles
# ============================================================

def fig_per_layer_selectivity(results_dir: Path, random_results_dir: Optional[Path],
                               figures_dir: Path):
    """Two-panel fig: trained (left) vs random (right), mean |t| per layer."""
    p2 = try_load_json(results_dir / "phase2_localization.json")
    if p2 is None:
        return
    p2_rand = try_load_json(random_results_dir / "phase2_localization.json") if random_results_dir else None

    def extract_per_layer(p2_json):
        """Supports two JSON schemas:
          (A) flat: {"per_layer_mean_t_abs": {domain: [v0, v1, ...]}}
          (B) nested: {"per_layer": {domain: {"per_layer": [{layer, mean_abs_t}, ...]}}}
              which is what run_everything.py's run_phase2_per_layer_inline writes.
        """
        if p2_json is None:
            return None
        flat = p2_json.get("per_layer_mean_t_abs") or p2_json.get("per_layer_mean_t")
        if flat:
            return flat
        nested = p2_json.get("per_layer")
        if nested and isinstance(nested, dict):
            out = {}
            for d, v in nested.items():
                if isinstance(v, dict) and "per_layer" in v:
                    out[d] = [row.get("mean_abs_t", row.get("mean_t", 0.0))
                              for row in v["per_layer"]]
            if out:
                return out
        return None

    per_layer = extract_per_layer(p2)
    per_layer_rand = extract_per_layer(p2_rand)

    if per_layer is None:
        print("  [skip] no per-layer data in phase2_localization.json")
        return

    # per_layer: {domain: [t_layer_0, t_layer_1, ...]}
    n_layers = max(len(v) for v in per_layer.values())

    fig, axes = plt.subplots(1, 2 if per_layer_rand else 1,
                              figsize=(12 if per_layer_rand else 6.5, 4.5),
                              sharey=True)
    if not isinstance(axes, (list, np.ndarray)):
        axes = [axes]

    for ax, data, title in zip(
        axes,
        [per_layer, per_layer_rand] if per_layer_rand else [per_layer],
        ["Trained", "Random init"] if per_layer_rand else ["Trained"],
    ):
        for d in DOMAINS:
            if d in data:
                ys = data[d]
                xs = list(range(len(ys)))
                ax.plot(xs, ys, "-", color=DOMAIN_COLORS[d], label=DOMAIN_LABELS[d],
                       linewidth=2, marker="o", markersize=3)
        ax.set_xlabel("Layer")
        ax.set_title(title)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel(r"Mean $|t|$ (top 1% dims)")
    axes[0].legend(frameon=False)

    plt.tight_layout()
    save_both(fig, figures_dir, "fig1_per_layer_selectivity")


# ============================================================
# Figure 2: Pairwise CKA heatmap (trained + random side by side)
# ============================================================

def fig_cka_heatmap(results_dir: Path, random_results_dir: Optional[Path],
                     figures_dir: Path):
    p1 = try_load_json(results_dir / "phase1_geometry.json")
    if p1 is None:
        return
    p1_rand = try_load_json(random_results_dir / "phase1_geometry.json") if random_results_dir else None

    def build_matrix(data):
        pairwise = data.get("pairwise_cka") or data.get("cka") or data.get("cka_pairs")
        if pairwise is None:
            return None
        M = np.full((4, 4), np.nan)
        for i, a in enumerate(DOMAINS):
            for j, b in enumerate(DOMAINS):
                if i == j:
                    M[i, j] = 1.0
                    continue
                # Try all key formats. run_everything.py writes tuple str keys.
                candidates = [
                    f"('{a}', '{b}')", f"('{b}', '{a}')",
                    f"{a}_vs_{b}", f"{b}_vs_{a}",
                ]
                for key in candidates:
                    if key in pairwise:
                        M[i, j] = pairwise[key]
                        break
        return M

    M_trained = build_matrix(p1)
    M_random  = build_matrix(p1_rand) if p1_rand else None

    if M_trained is None:
        print("  [skip] no pairwise_cka in phase1_geometry.json")
        return

    panels = [("Trained", M_trained)]
    if M_random is not None:
        panels.append(("Random init", M_random))

    fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 4.5),
                              squeeze=False)
    axes = axes[0]

    for ax, (title, M) in zip(axes, panels):
        im = ax.imshow(M, cmap="RdBu_r", vmin=0, vmax=1, aspect="equal")
        for i in range(4):
            for j in range(4):
                if not np.isnan(M[i, j]):
                    color = "white" if abs(M[i, j] - 0.5) > 0.3 else "black"
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                           color=color, fontsize=10)
        ax.set_xticks(range(4)); ax.set_xticklabels([DOMAIN_LABELS[d] for d in DOMAINS], rotation=30, ha="right")
        ax.set_yticks(range(4)); ax.set_yticklabels([DOMAIN_LABELS[d] for d in DOMAINS])
        ax.set_title(title)

    fig.colorbar(im, ax=axes, label="CKA", shrink=0.7)
    save_both(fig, figures_dir, "fig2_cka_heatmap")


# ============================================================
# Figure 3: t-SNE of last-layer hidden states
# ============================================================

def fig_tsne(hs_dir: Path, random_hs_dir: Optional[Path], figures_dir: Path,
             max_per_domain: int = 250):
    """Requires hidden state .npy files. Expensive."""
    try:
        from sklearn.manifold import TSNE
    except ImportError:
        print("  [skip] sklearn not available for t-SNE")
        return

    def load_and_tsne(hs_dir):
        xs, ys = [], []
        for d in DOMAINS:
            path = hs_dir / f"{d}_hidden_states.npy"
            if not path.exists():
                print(f"  [skip tsne] missing {path}")
                return None, None
            hs = np.load(path)  # (n, L, D)
            n = min(hs.shape[0], max_per_domain)
            x = hs[:n, -1, :]  # last layer
            xs.append(x)
            ys.extend([d] * n)
        X = np.concatenate(xs, axis=0).astype(np.float32)
        # fp16 → float32; mean-center and normalize for stability
        X -= X.mean(axis=0, keepdims=True)
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms < 1e-8] = 1.0
        X /= norms
        # Handle sklearn API change: n_iter renamed to max_iter in sklearn 1.5+
        try:
            Z = TSNE(n_components=2, perplexity=30, init="pca", random_state=42,
                     max_iter=1000).fit_transform(X)
        except TypeError:
            Z = TSNE(n_components=2, perplexity=30, init="pca", random_state=42,
                     n_iter=1000).fit_transform(X)
        return Z, ys

    Z_trained, ys_trained = load_and_tsne(hs_dir)
    if Z_trained is None:
        return
    Z_random, ys_random = (load_and_tsne(random_hs_dir)
                            if random_hs_dir else (None, None))

    panels = [("Trained", Z_trained, ys_trained)]
    if Z_random is not None:
        panels.append(("Random init", Z_random, ys_random))

    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 5.5),
                              squeeze=False)
    axes = axes[0]

    for ax, (title, Z, ys) in zip(axes, panels):
        for d in DOMAINS:
            mask = [y == d for y in ys]
            if any(mask):
                ax.scatter(Z[mask, 0], Z[mask, 1],
                          c=DOMAIN_COLORS[d], label=DOMAIN_LABELS[d],
                          s=10, alpha=0.6, edgecolors="none")
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.set_title(title)
        ax.legend(frameon=False, markerscale=2, fontsize=9)

    plt.tight_layout()
    save_both(fig, figures_dir, "fig3_tsne")


# ============================================================
# Figure 4: CKA across layers
# ============================================================

def fig_cka_layer_evolution(results_dir: Path, random_results_dir: Optional[Path],
                             figures_dir: Path):
    p1 = try_load_json(results_dir / "phase1_geometry.json")
    if p1 is None:
        return
    p1_rand = try_load_json(random_results_dir / "phase1_geometry.json") if random_results_dir else None

    def layers_data(data):
        # Try various key formats used by different pipelines:
        #   run_everything.py writes "layer_evolution_cka"
        #   older code may have used "cka_per_layer" or "pairwise_cka_per_layer"
        return (data.get("layer_evolution_cka")
                or data.get("cka_per_layer")
                or data.get("pairwise_cka_per_layer"))

    trained = layers_data(p1)
    random = layers_data(p1_rand) if p1_rand else None
    if trained is None:
        print("  [skip] no cka_per_layer in phase1")
        return

    panels = [("Trained", trained)]
    if random:
        panels.append(("Random init", random))

    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 4.5),
                              squeeze=False, sharey=True)
    axes = axes[0]

    # fixed color palette per pair
    pairs = [
        ("language", "reasoning"), ("language", "emotion"), ("language", "tom"),
        ("reasoning", "emotion"), ("reasoning", "tom"), ("emotion", "tom"),
    ]
    pair_colors = plt.cm.tab10(np.linspace(0, 1, len(pairs)))

    for ax, (title, data) in zip(axes, panels):
        for (a, b), c in zip(pairs, pair_colors):
            # try various key formats. run_everything.py's layer_evolution_cka
            # uses str(tuple) -> "('language', 'reasoning')" format.
            candidates = [
                f"('{a}', '{b}')", f"('{b}', '{a}')",
                f"{a}_vs_{b}", f"{b}_vs_{a}",
                f"{a}-{b}", f"{b}-{a}",
                f"{a},{b}", f"{b},{a}",
            ]
            for key in candidates:
                if key in data:
                    ys = data[key]
                    xs = list(range(len(ys)))
                    label = f"{DOMAIN_LABELS[a]}–{DOMAIN_LABELS[b]}"
                    ax.plot(xs, ys, "-", color=c, label=label, linewidth=1.5)
                    break
        ax.set_xlabel("Layer")
        ax.set_title(title)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("CKA")
    axes[0].legend(frameon=False, fontsize=8, loc="best")

    plt.tight_layout()
    save_both(fig, figures_dir, "fig4_cka_layer_evolution")


# ============================================================
# Figure 5: Ablation sweep (specific vs random vs anti)
# ============================================================

def fig_ablation_sweep(results_dir: Path, random_results_dir: Optional[Path],
                        figures_dir: Path):
    exp1 = try_load_json(results_dir / "causal_validation" / "exp1_sweep.json")
    if exp1 is None:
        return
    exp1_rand = try_load_json(random_results_dir / "causal_validation" / "exp1_sweep.json") \
        if random_results_dir else None

    def extract_curves(exp1_data, ablate):
        if ablate not in exp1_data:
            return None
        sweep = exp1_data[ablate].get("sweep", {})
        if not sweep:
            return None
        bl = exp1_data[ablate].get("baseline", {}).get(ablate, {}).get("loss", 0.0)
        ks = sorted(int(k) for k in sweep.keys())
        specific, anti, rand_mean, rand_lo, rand_hi = [], [], [], [], []
        for k in ks:
            row = sweep[str(k)]
            specific.append(row.get("domain_specific", {}).get(ablate, {}).get("loss", bl) - bl)
            anti.append(    row.get("anti_selective", {}).get(ablate, {}).get("loss", bl) - bl)
            rand_runs = row.get("random_runs", [])
            rand_drops = [r.get(ablate, {}).get("loss", bl) - bl for r in rand_runs
                          if r.get(ablate, {}).get("loss") is not None]
            if rand_drops:
                rand_mean.append(np.mean(rand_drops))
                rand_lo.append(np.percentile(rand_drops, 2.5))
                rand_hi.append(np.percentile(rand_drops, 97.5))
            else:
                rand_mean.append(0.0); rand_lo.append(0.0); rand_hi.append(0.0)
        return ks, specific, anti, rand_mean, rand_lo, rand_hi

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), squeeze=False)
    axes = axes.flatten()

    for idx, ablate in enumerate(DOMAINS):
        ax = axes[idx]
        curves = extract_curves(exp1, ablate)
        if curves is None:
            ax.set_visible(False); continue
        ks, spec, anti, rm, rlo, rhi = curves
        color = DOMAIN_COLORS[ablate]
        ax.plot(ks, spec, "o-", color=color, linewidth=2, markersize=4,
                label="Domain-specific (top-|t|)")
        ax.plot(ks, anti, "s--", color=color, alpha=0.5, linewidth=1.5, markersize=3,
                label="Anti-selective (bottom-|t|)")
        ax.fill_between(ks, rlo, rhi, color="gray", alpha=0.2, label="Random (95% CI)")
        ax.plot(ks, rm, "-", color="gray", linewidth=1, label="Random mean")

        # overlay random-model curve if available
        if exp1_rand:
            curves_r = extract_curves(exp1_rand, ablate)
            if curves_r:
                ax.plot(curves_r[0], curves_r[1], ":", color=color, alpha=0.6,
                       linewidth=1.5, label="Random-model specific")

        ax.set_xscale("log")
        ax.set_xlabel("k (dims ablated)")
        ax.set_ylabel(r"$\Delta$ Loss")
        ax.set_title(f"Ablate {DOMAIN_LABELS[ablate]}  →  Test {DOMAIN_LABELS[ablate]}")
        ax.axhline(y=0, color="black", linewidth=0.5, linestyle=":")
        ax.legend(fontsize=7, loc="best")
        ax.grid(alpha=0.2)

    plt.suptitle("Ablation sweep: domain-specific vs.  random / anti-selective",
                 fontsize=14, y=1.00)
    plt.tight_layout()
    save_both(fig, figures_dir, "fig5_ablation_sweep")


# ============================================================
# Figure 6: Steering (α vs self-domain loss)
# ============================================================

def fig_steering(results_dir: Path, random_results_dir: Optional[Path],
                  figures_dir: Path):
    exp5 = try_load_json(results_dir / "causal_validation" / "exp5_steering.json")
    if exp5 is None:
        return
    exp5_rand = try_load_json(random_results_dir / "causal_validation" / "exp5_steering.json") \
        if random_results_dir else None

    def extract(exp5_data, steer):
        if steer not in exp5_data:
            return None
        alpha_map = exp5_data[steer]
        alphas = sorted(float(a) for a in alpha_map.keys())
        self_losses = []
        other_losses = {d: [] for d in DOMAINS if d != steer}
        for a in alphas:
            entry = alpha_map.get(f"{a:+.1f}", alpha_map.get(str(a)))
            if entry is None:
                continue
            for d in DOMAINS:
                loss = entry.get(d, {}).get("loss") if isinstance(entry.get(d), dict) else entry.get(d)
                if loss is None:
                    continue
                if d == steer:
                    self_losses.append(loss)
                else:
                    other_losses[d].append(loss)
        return alphas, self_losses, other_losses

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), squeeze=False)
    axes = axes.flatten()

    for idx, steer in enumerate(DOMAINS):
        ax = axes[idx]
        got = extract(exp5, steer)
        if got is None:
            ax.set_visible(False); continue
        alphas, self_losses, other_losses = got
        ax.plot(alphas, self_losses, "o-", color=DOMAIN_COLORS[steer],
                linewidth=2.5, markersize=6, label=f"Self ({DOMAIN_LABELS[steer]})")
        for d, ys in other_losses.items():
            if ys:
                ax.plot(alphas[:len(ys)], ys, "--", color=DOMAIN_COLORS[d],
                       alpha=0.5, linewidth=1, label=DOMAIN_LABELS[d])

        if exp5_rand:
            got_r = extract(exp5_rand, steer)
            if got_r:
                ax.plot(got_r[0], got_r[1], ":", color=DOMAIN_COLORS[steer],
                       alpha=0.6, linewidth=2, label="Self (random model)")

        ax.axvline(x=0, color="black", linewidth=0.5, linestyle=":")
        ax.set_xlabel(r"$\alpha$ (steering strength)")
        ax.set_ylabel("Loss")
        ax.set_title(f"Steer along {DOMAIN_LABELS[steer]} direction")
        ax.legend(fontsize=7, loc="best")
        ax.grid(alpha=0.2)

    plt.suptitle("Representation steering: U-shape in trained, monotonic/flat in random",
                 fontsize=14, y=1.00)
    plt.tight_layout()
    save_both(fig, figures_dir, "fig6_steering")


# ============================================================
# Figure 7: Cross-task specificity matrix
# ============================================================

def fig_cross_task_matrix(results_dir: Path, figures_dir: Path,
                           k: Optional[int] = None):
    """
    Deprecated single-model version. Kept for backward compat.
    Prefer fig_sigma_ic_crossmodel which takes both 1B + 8B.
    """
    mat_json = try_load_json(results_dir / "causal_validation" / "cross_task_matrix.json")
    if mat_json is None:
        print("  [hint] run: python cross_task_analysis.py analyze --results-dir", results_dir)
        return

    matrices = mat_json.get("matrices", {})
    if not matrices:
        return

    if k is None:
        k = sorted(int(k) for k in matrices.keys())[-1]
    k_str = str(k)
    if k_str not in matrices:
        print(f"  [skip] k={k} not in cross_task_matrix.json; available: {list(matrices.keys())}")
        return

    mat = matrices[k_str]
    delta_spec = mat.get("delta_specific", {})
    M = np.full((4, 4), np.nan)
    for i, ablate in enumerate(DOMAINS):
        for j, test in enumerate(DOMAINS):
            v = delta_spec.get(ablate, {}).get(test)
            if v is not None:
                M[i, j] = v

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    vmax = np.nanmax(np.abs(M)) * 1.05
    im = ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="equal")
    for i in range(4):
        for j in range(4):
            if not np.isnan(M[i, j]):
                color = "white" if abs(M[i, j]) > vmax * 0.6 else "black"
                is_diag = (i == j)
                ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center",
                       color=color, fontsize=11,
                       fontweight="bold" if is_diag else "normal")
    ax.set_xticks(range(4))
    ax.set_xticklabels([DOMAIN_LABELS[d] for d in DOMAINS], rotation=30, ha="right")
    ax.set_yticks(range(4))
    ax.set_yticklabels([DOMAIN_LABELS[d] for d in DOMAINS])
    ax.set_xlabel("Test domain")
    ax.set_ylabel("Ablated domain")
    ax.set_title(f"Cross-task specificity matrix (k={k})\n"
                  r"$\Delta$ Loss = specific − baseline")
    fig.colorbar(im, ax=ax, label=r"$\Delta$ Loss", shrink=0.7)
    plt.tight_layout()
    save_both(fig, figures_dir, "fig7_cross_task_matrix_legacy")


def fig_sigma_ic_crossmodel(matrix_1b_path: Path, matrix_8b_path: Path,
                              figures_dir: Path,
                              sigma_k_1b: int = 20, sigma_k_8b: int = 100,
                              ic_k_1b: int = 20, ic_k_8b: int = 100,
                              matrix_1b_random_path: Optional[Path] = None,
                              matrix_8b_random_path: Optional[Path] = None):
    """
    New Figure 7: three panels showing σ matrix + cross-model IC + k-sweep.

    Panel A: σ matrix for 8B trained at the best representative k.
             Shows fragility-normalized cross-task deltas; diagonal=1 by
             construction (ish), off-diagonal should be near 0 for a truly
             specific network.
    Panel B: IC bar chart, 1B + 8B side-by-side at a common ratio-matched k*.
             With bootstrap CI error bars + p-value stars.
    Panel C: IC sweep across k for both models — shows that ToM has a
             wide operating window in 8B, narrow in 1B. If random matrices
             are provided, also overlays 1B-random and 8B-random ToM as
             dashed grey lines for visual baseline comparison.
    """
    m1b = try_load_json(matrix_1b_path)
    m8b = try_load_json(matrix_8b_path)
    if m1b is None or m8b is None:
        print("  [skip] missing cross_task_matrix.json for 1B or 8B")
        return

    mats_1b = m1b.get("matrices", {})
    mats_8b = m8b.get("matrices", {})

    m1b_rand = try_load_json(matrix_1b_random_path) if matrix_1b_random_path else None
    m8b_rand = try_load_json(matrix_8b_random_path) if matrix_8b_random_path else None
    mats_1b_rand = m1b_rand.get("matrices", {}) if m1b_rand else {}
    mats_8b_rand = m8b_rand.get("matrices", {}) if m8b_rand else {}

    def get_sigma_mat(mats, k):
        mat = mats.get(str(k))
        if mat is None:
            return None
        sigma = mat.get("sigma_matrix", {})
        M = np.full((4, 4), np.nan)
        for i, a in enumerate(DOMAINS):
            for j, t in enumerate(DOMAINS):
                v = sigma.get(a, {}).get(t)
                if v is not None:
                    M[i, j] = v
        return M

    def get_ic_p_ci(mats, k):
        mat = mats.get(str(k))
        if mat is None:
            return None, None, None
        ic = mat.get("IC", {})
        p = mat.get("IC_pvalue_permutation", {})
        ci = mat.get("IC_ci95", {})
        return ic, p, ci

    fig = plt.figure(figsize=(14, 4.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.2, 1.3], wspace=0.42)

    # ---------- Panel A: σ matrix, 8B at sigma_k_8b ----------
    ax1 = fig.add_subplot(gs[0, 0])
    M = get_sigma_mat(mats_8b, sigma_k_8b)
    if M is not None:
        # clip for display (some σ values are ±15 due to small denominators)
        M_disp = np.clip(M, -3, 3)
        im = ax1.imshow(M_disp, cmap="RdBu_r", vmin=-3, vmax=3, aspect="equal")
        for i in range(4):
            for j in range(4):
                if not np.isnan(M[i, j]):
                    color = "white" if abs(M_disp[i, j]) > 1.8 else "black"
                    fw = "bold" if i == j else "normal"
                    # if original out of [-3,3], annotate with ↑/↓ marker
                    txt = f"{M[i, j]:+.2f}"
                    if M[i, j] > 3:
                        txt = f">3"
                    elif M[i, j] < -3:
                        txt = f"<-3"
                    ax1.text(j, i, txt, ha="center", va="center",
                            color=color, fontsize=10, fontweight=fw)
        ax1.set_xticks(range(4))
        ax1.set_xticklabels([DOMAIN_LABELS[d] for d in DOMAINS], rotation=30, ha="right", fontsize=10)
        ax1.set_yticks(range(4))
        ax1.set_yticklabels([DOMAIN_LABELS[d] for d in DOMAINS], fontsize=10)
        ax1.set_xlabel("Test domain", fontsize=11)
        ax1.set_ylabel("Ablated domain", fontsize=11)
        ax1.set_title(f"(A) $\\sigma$ matrix, 8B ($k={sigma_k_8b}$)", fontsize=12)
        cbar = fig.colorbar(im, ax=ax1, shrink=0.75, pad=0.03)
        cbar.set_label(r"$\sigma$", fontsize=11)
    else:
        ax1.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax1.transAxes)

    # ---------- Panel B: IC bar chart (1B + 8B at matched ratio, k/D=1%) ----------
    # 1B k=20 (1% of 2048), 8B k=50 (1.2% of 4096) — matched
    ax2 = fig.add_subplot(gs[0, 1])
    ic1, p1, ci1 = get_ic_p_ci(mats_1b, ic_k_1b)
    ic8, p8, ci8 = get_ic_p_ci(mats_8b, ic_k_8b)
    if ic1 and ic8:
        x = np.arange(4)
        width = 0.35
        ic1_vals = [ic1.get(d, 0) for d in DOMAINS]
        ic8_vals = [ic8.get(d, 0) for d in DOMAINS]

        def ci_err(ci_dict, ic_dict):
            lo, hi = [], []
            for d in DOMAINS:
                cid = ci_dict.get(d)
                icd = ic_dict.get(d, 0)
                if cid is not None:
                    lo.append(icd - cid[0])
                    hi.append(cid[1] - icd)
                else:
                    lo.append(0); hi.append(0)
            return np.array([lo, hi])

        err1 = ci_err(ci1, ic1)
        err8 = ci_err(ci8, ic8)
        colors_1b = ['#88bde6' if v >= 0 else '#e89288' for v in ic1_vals]
        colors_8b = ['#1f77b4' if v >= 0 else '#d62728' for v in ic8_vals]

        bars1 = ax2.bar(x - width/2, ic1_vals, width,
                        yerr=err1, capsize=3,
                        label=f"1B ($k={ic_k_1b}$)",
                        color=colors_1b, edgecolor='black', linewidth=0.6)
        bars2 = ax2.bar(x + width/2, ic8_vals, width,
                        yerr=err8, capsize=3,
                        label=f"8B ($k={ic_k_8b}$)",
                        color=colors_8b, edgecolor='black', linewidth=0.6)

        # Significance stars
        for i, d in enumerate(DOMAINS):
            for off, ic_d, p_d in [(-width/2, ic1_vals[i], p1.get(d)),
                                    (+width/2, ic8_vals[i], p8.get(d))]:
                if p_d is not None and ic_d > 0:
                    if p_d < 0.001: s = "***"
                    elif p_d < 0.01: s = "**"
                    elif p_d < 0.05: s = "*"
                    else: s = ""
                    if s:
                        ax2.text(i + off, ic_d + 0.01, s,
                                 ha='center', va='bottom', fontsize=11, fontweight='bold')

        ax2.axhline(0, color='black', linewidth=0.6)
        ax2.set_xticks(x)
        ax2.set_xticklabels([DOMAIN_LABELS[d] for d in DOMAINS], rotation=0, fontsize=10)
        ax2.set_ylabel("Interaction contrast  IC", fontsize=11)
        ax2.set_title(f"(B) IC by domain, ratio-matched $k/D{{\\approx}}1\\%$", fontsize=12)
        ax2.legend(loc='upper left', fontsize=9, framealpha=0.9)
        ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)

    # ---------- Panel C: IC across k sweep, for ToM only (star result) ----------
    ax3 = fig.add_subplot(gs[0, 2])
    ks_1b = sorted(int(k) for k in mats_1b.keys())
    ks_8b = sorted(int(k) for k in mats_8b.keys())

    def ic_sweep(mats, ks, domain):
        vals, errs_lo, errs_hi, ps = [], [], [], []
        for k in ks:
            mat = mats.get(str(k))
            if mat is None:
                vals.append(np.nan); errs_lo.append(0.0); errs_hi.append(0.0); ps.append(1.0)
                continue
            ic = mat.get("IC", {}).get(domain)
            ci = mat.get("IC_ci95", {}).get(domain)
            p = mat.get("IC_pvalue_permutation", {}).get(domain, 1.0)
            vals.append(ic if ic is not None else np.nan)
            if ci is not None and ic is not None:
                errs_lo.append(max(0.0, ic - ci[0]))
                errs_hi.append(max(0.0, ci[1] - ic))
            else:
                errs_lo.append(0.0); errs_hi.append(0.0)
            ps.append(p if p is not None else 1.0)
        return np.array(vals), np.array([errs_lo, errs_hi]), np.array(ps)

    # ToM is the star — plot both trained models' IC vs k with error bars.
    # If random-init matrices are available, overlay them as greyed dashed lines
    # so reviewers see that trained models show a peak while random controls stay flat near zero.
    for model_label, mats, ks, color in [("1B trained", mats_1b, ks_1b, "#ff7f0e"),
                                          ("8B trained", mats_8b, ks_8b, "#1f77b4")]:
        v, e, p = ic_sweep(mats, ks, "tom")
        ax3.errorbar(ks, v, yerr=e, fmt='o-', color=color,
                     label=model_label, linewidth=1.8, markersize=6,
                     capsize=2.5, alpha=0.9, zorder=3)
        # mark significant points
        sig = p < 0.01
        if sig.any():
            ax3.scatter(np.array(ks)[sig], v[sig], s=110, facecolors='none',
                        edgecolors=color, linewidth=2.0, zorder=5)

    # Random-init baselines (if available): dashed, desaturated
    if mats_1b_rand:
        ks_1b_r = sorted(int(k) for k in mats_1b_rand.keys())
        v, e, p = ic_sweep(mats_1b_rand, ks_1b_r, "tom")
        ax3.errorbar(ks_1b_r, v, yerr=e, fmt='s--', color="#ffcc99",
                     label="1B random", linewidth=1.2, markersize=4,
                     capsize=2, alpha=0.8, zorder=2)
    if mats_8b_rand:
        ks_8b_r = sorted(int(k) for k in mats_8b_rand.keys())
        v, e, p = ic_sweep(mats_8b_rand, ks_8b_r, "tom")
        ax3.errorbar(ks_8b_r, v, yerr=e, fmt='s--', color="#a6c8e6",
                     label="8B random", linewidth=1.2, markersize=4,
                     capsize=2, alpha=0.8, zorder=2)

    ax3.axhline(0, color='black', linewidth=0.5, linestyle='--', alpha=0.5)
    ax3.set_xscale('log')
    ax3.set_xlabel("$k$ (dims ablated)", fontsize=11)
    ax3.set_ylabel("IC[ToM]", fontsize=11)
    ax3.set_title("(C) ToM IC vs.\\ $k$ — trained vs.\\ random", fontsize=12)
    ax3.legend(loc='upper left', fontsize=8, ncol=1)
    ax3.spines['top'].set_visible(False); ax3.spines['right'].set_visible(False)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    save_both(fig, figures_dir, "fig7_sigma_ic")


def fig_ic_across_domains(matrix_1b_path: Path, matrix_8b_path: Path,
                          figures_dir: Path,
                          matrix_1b_random_path: Optional[Path] = None,
                          matrix_8b_random_path: Optional[Path] = None):
    """
    Supplementary figure: IC across k for ALL four domains, both models.
    2x2 grid. If random matrices are available, overlays 1B-random and 8B-random
    as dashed desaturated lines so the reader sees chance-level behavior.
    """
    m1b = try_load_json(matrix_1b_path)
    m8b = try_load_json(matrix_8b_path)
    if m1b is None or m8b is None:
        return
    mats_1b = m1b.get("matrices", {})
    mats_8b = m8b.get("matrices", {})
    ks_1b = sorted(int(k) for k in mats_1b.keys())
    ks_8b = sorted(int(k) for k in mats_8b.keys())

    m1b_rand = try_load_json(matrix_1b_random_path) if matrix_1b_random_path else None
    m8b_rand = try_load_json(matrix_8b_random_path) if matrix_8b_random_path else None
    mats_1b_rand = m1b_rand.get("matrices", {}) if m1b_rand else {}
    mats_8b_rand = m8b_rand.get("matrices", {}) if m8b_rand else {}
    ks_1b_r = sorted(int(k) for k in mats_1b_rand.keys()) if mats_1b_rand else []
    ks_8b_r = sorted(int(k) for k in mats_8b_rand.keys()) if mats_8b_rand else []

    def ic_sweep(mats, ks, domain):
        vals, errs_lo, errs_hi, ps = [], [], [], []
        for k in ks:
            mat = mats.get(str(k))
            if mat is None:
                vals.append(np.nan); errs_lo.append(0.0); errs_hi.append(0.0); ps.append(1.0)
                continue
            ic = mat.get("IC", {}).get(domain)
            ci = mat.get("IC_ci95", {}).get(domain)
            p = mat.get("IC_pvalue_permutation", {}).get(domain, 1.0)
            vals.append(ic if ic is not None else np.nan)
            if ci is not None and ic is not None:
                errs_lo.append(max(0.0, ic - ci[0]))
                errs_hi.append(max(0.0, ci[1] - ic))
            else:
                errs_lo.append(0.0); errs_hi.append(0.0)
            ps.append(p if p is not None else 1.0)
        return np.array(vals), np.array([errs_lo, errs_hi]), np.array(ps)

    fig, axes_grid = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    axes = axes_grid.flatten()
    for ax, d in zip(axes, DOMAINS):
        # Trained models: solid lines
        for model_label, mats, ks, color in [("1B trained", mats_1b, ks_1b, "#ff7f0e"),
                                              ("8B trained", mats_8b, ks_8b, "#1f77b4")]:
            v, e, p = ic_sweep(mats, ks, d)
            ax.errorbar(ks, v, yerr=e, fmt='o-', color=color,
                        label=model_label, linewidth=1.8, markersize=6,
                        capsize=3, alpha=0.9, zorder=3)
            sig = p < 0.01
            if sig.any():
                ax.scatter(np.array(ks)[sig], v[sig], s=110, facecolors='none',
                           edgecolors=color, linewidth=2.0, zorder=5)
        # Random baselines: dashed, desaturated
        if mats_1b_rand:
            v, e, p = ic_sweep(mats_1b_rand, ks_1b_r, d)
            ax.errorbar(ks_1b_r, v, yerr=e, fmt='s--', color="#ffcc99",
                        label="1B random", linewidth=1.2, markersize=4,
                        capsize=2, alpha=0.8, zorder=2)
            sig = p < 0.01
            if sig.any():
                ax.scatter(np.array(ks_1b_r)[sig], v[sig], s=70, facecolors='none',
                           edgecolors="#ffcc99", linewidth=1.4, zorder=4)
        if mats_8b_rand:
            v, e, p = ic_sweep(mats_8b_rand, ks_8b_r, d)
            ax.errorbar(ks_8b_r, v, yerr=e, fmt='s--', color="#a6c8e6",
                        label="8B random", linewidth=1.2, markersize=4,
                        capsize=2, alpha=0.8, zorder=2)
            sig = p < 0.01
            if sig.any():
                ax.scatter(np.array(ks_8b_r)[sig], v[sig], s=70, facecolors='none',
                           edgecolors="#a6c8e6", linewidth=1.4, zorder=4)

        ax.axhline(0, color='black', linewidth=0.5, linestyle='--', alpha=0.5)
        ax.set_xscale('log')
        ax.set_xlabel("$k$ (dims ablated)", fontsize=11)
        ax.set_ylabel("IC", fontsize=11)
        ax.set_title(DOMAIN_LABELS[d], fontsize=13)
        if d == DOMAINS[0]:
            ax.legend(fontsize=8, loc='upper left', ncol=1)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_both(fig, figures_dir, "fig8_ic_sweep_all_domains")


def fig_fragility_vs_ratio(matrix_1b_path: Path, matrix_8b_path: Path,
                           figures_dir: Path,
                           D_1b: int = 2048, D_8b: int = 4096):
    """
    Supplementary figure: fragility (δ_random averaged across domains) vs k/D ratio.
    Shows that 1B has ~3-5x higher fragility at matched ratio, explaining why
    1B's operating window is narrower.
    """
    m1b = try_load_json(matrix_1b_path)
    m8b = try_load_json(matrix_8b_path)
    if m1b is None or m8b is None:
        return
    mats_1b = m1b.get("matrices", {})
    mats_8b = m8b.get("matrices", {})

    def frag_vs_ratio(mats, D):
        ratios, fragilities = [], []
        for k_str, mat in mats.items():
            k = int(k_str)
            frag = mat.get("fragility", {})
            vals = [frag.get(d) for d in DOMAINS if frag.get(d) is not None]
            if vals:
                ratios.append(k / D)
                fragilities.append(np.mean(vals))
        idx = np.argsort(ratios)
        return np.array(ratios)[idx], np.array(fragilities)[idx]

    r1, f1 = frag_vs_ratio(mats_1b, D_1b)
    r8, f8 = frag_vs_ratio(mats_8b, D_8b)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(r1 * 100, f1, 'o-', color="#ff7f0e", label=f"1B ($D={D_1b}$)",
            linewidth=2, markersize=7)
    ax.plot(r8 * 100, f8, 's-', color="#1f77b4", label=f"8B ($D={D_8b}$)",
            linewidth=2, markersize=7)
    ax.set_xlabel(r"$k/D$ ratio (%)", fontsize=12)
    ax.set_ylabel("Mean fragility  $\\overline{\\delta_{\\mathrm{random}}}$", fontsize=12)
    ax.set_title("Task fragility scales inversely with model size\nat matched $k/D$", fontsize=12)
    ax.set_xscale('log')
    ax.legend(fontsize=10)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_both(fig, figures_dir, "fig9_fragility_scaling")


# ============================================================
# Main
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--random-results-dir", type=Path, default=None)
    ap.add_argument("--hidden-states-dir", type=Path, default=None,
                    help="For t-SNE only")
    ap.add_argument("--random-hidden-states-dir", type=Path, default=None)
    ap.add_argument("--figures-dir", type=Path, required=True)
    ap.add_argument("--skip", nargs="*", default=[],
                    help="Skip specific figures: 1, 2, 3, 4, 5, 6, 7, 7v2, 8, 9")
    ap.add_argument("--cross-task-k", type=int, default=None)
    # New optional: pass 1B + 8B matrix paths to produce fig7v2 + fig8 + fig9
    ap.add_argument("--matrix-1b", type=Path, default=None,
                    help="1B cross_task_matrix.json — enables new Fig 7/8/9")
    ap.add_argument("--matrix-8b", type=Path, default=None,
                    help="8B cross_task_matrix.json — enables new Fig 7/8/9")
    ap.add_argument("--matrix-1b-random", type=Path, default=None,
                    help="1B random-init cross_task_matrix.json — overlays baseline on Fig 7C + Fig 8")
    ap.add_argument("--matrix-8b-random", type=Path, default=None,
                    help="8B random-init cross_task_matrix.json — overlays baseline on Fig 7C + Fig 8")
    ap.add_argument("--sigma-k-1b", type=int, default=20,
                    help="k for 1B σ matrix in Fig 7 (default k=20, ~1% of D=2048)")
    ap.add_argument("--sigma-k-8b", type=int, default=100,
                    help="k for 8B σ matrix in Fig 7 (default k=100, ~2.5% of D=4096)")
    ap.add_argument("--ic-k-1b", type=int, default=20,
                    help="k for 1B IC bars in Fig 7 (default k=20)")
    ap.add_argument("--ic-k-8b", type=int, default=100,
                    help="k for 8B IC bars in Fig 7 (default k=100)")
    ap.add_argument("--D-1b", type=int, default=2048)
    ap.add_argument("--D-8b", type=int, default=4096)
    args = ap.parse_args()

    args.figures_dir.mkdir(parents=True, exist_ok=True)
    print(f"Regenerating figures for {args.results_dir.name}")
    print(f"  → {args.figures_dir}")

    if "1" not in args.skip:
        print("\n[Fig 1] per-layer selectivity")
        fig_per_layer_selectivity(args.results_dir, args.random_results_dir, args.figures_dir)
    if "2" not in args.skip:
        print("\n[Fig 2] CKA heatmap")
        fig_cka_heatmap(args.results_dir, args.random_results_dir, args.figures_dir)
    if "3" not in args.skip and args.hidden_states_dir:
        print("\n[Fig 3] t-SNE")
        fig_tsne(args.hidden_states_dir, args.random_hidden_states_dir, args.figures_dir)
    if "4" not in args.skip:
        print("\n[Fig 4] CKA layer evolution")
        fig_cka_layer_evolution(args.results_dir, args.random_results_dir, args.figures_dir)
    if "5" not in args.skip:
        print("\n[Fig 5] ablation sweep")
        fig_ablation_sweep(args.results_dir, args.random_results_dir, args.figures_dir)
    if "6" not in args.skip:
        print("\n[Fig 6] steering")
        fig_steering(args.results_dir, args.random_results_dir, args.figures_dir)
    if "7" not in args.skip:
        print("\n[Fig 7-legacy] cross-task specificity matrix (single-model)")
        fig_cross_task_matrix(args.results_dir, args.figures_dir, k=args.cross_task_k)

    # NEW: σ/IC cross-model figures (require 1B + 8B matrices)
    if args.matrix_1b and args.matrix_8b:
        if "7v2" not in args.skip:
            print("\n[Fig 7] σ / IC cross-model (new)")
            fig_sigma_ic_crossmodel(args.matrix_1b, args.matrix_8b,
                                     args.figures_dir,
                                     sigma_k_1b=args.sigma_k_1b,
                                     sigma_k_8b=args.sigma_k_8b,
                                     ic_k_1b=args.ic_k_1b,
                                     ic_k_8b=args.ic_k_8b,
                                     matrix_1b_random_path=args.matrix_1b_random,
                                     matrix_8b_random_path=args.matrix_8b_random)
        if "8" not in args.skip:
            print("\n[Fig 8] IC sweep across k (all domains)")
            fig_ic_across_domains(args.matrix_1b, args.matrix_8b, args.figures_dir,
                                  matrix_1b_random_path=args.matrix_1b_random,
                                  matrix_8b_random_path=args.matrix_8b_random)
        if "9" not in args.skip:
            print("\n[Fig 9] fragility vs k/D ratio")
            fig_fragility_vs_ratio(args.matrix_1b, args.matrix_8b,
                                     args.figures_dir,
                                     D_1b=args.D_1b, D_8b=args.D_8b)

    print(f"\nDone — figures in {args.figures_dir}")


if __name__ == "__main__":
    main()