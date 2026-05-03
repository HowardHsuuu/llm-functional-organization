from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from brainlike_eval.io import ensure_dir, load_json


DOMAINS = ["language", "reasoning", "emotion", "tom"]
DOMAIN_LABELS = {
    "language": "Language",
    "reasoning": "Reasoning",
    "emotion": "Emotion",
    "tom": "ToM",
}
DOMAIN_COLORS = {
    "language": "#1f77b4",
    "reasoning": "#ff7f0e",
    "emotion": "#2ca02c",
    "tom": "#d62728",
}


def generate_standard_figures(
    results_dir: str | Path,
    figures_dir: str | Path,
    *,
    random_results_dir: str | Path | None = None,
    hidden_states_dir: str | Path | None = None,
    random_hidden_states_dir: str | Path | None = None,
    max_tsne_per_domain: int = 250,
    formats: tuple[str, ...] = ("png", "pdf"),
) -> list[Path]:
    results_dir = Path(results_dir)
    figures_dir = ensure_dir(figures_dir)
    random_results = Path(random_results_dir) if random_results_dir else None
    hidden_states = Path(hidden_states_dir) if hidden_states_dir else None
    random_hidden_states = Path(random_hidden_states_dir) if random_hidden_states_dir else None

    written: list[Path] = []
    written.extend(plot_per_layer_selectivity(results_dir, figures_dir, random_results, formats))
    written.extend(plot_cka_heatmap(results_dir, figures_dir, random_results, formats))
    written.extend(plot_cka_layer_evolution(results_dir, figures_dir, random_results, formats))
    written.extend(plot_rsa_summary(results_dir, figures_dir, formats))
    written.extend(plot_connectivity(results_dir, figures_dir, formats))
    written.extend(plot_topology_summary(results_dir, figures_dir, formats))
    written.extend(plot_ablation_sweep(results_dir, figures_dir, random_results, formats))
    written.extend(plot_steering(results_dir, figures_dir, random_results, formats))
    if hidden_states:
        written.extend(
            plot_tsne(
                hidden_states,
                figures_dir,
                random_hidden_states,
                max_per_domain=max_tsne_per_domain,
                formats=formats,
            )
        )
    return written


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "legend.fontsize": 8,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )
    return plt


def _save(fig: Any, figures_dir: Path, stem: str, formats: tuple[str, ...]) -> list[Path]:
    plt = _plt()
    ensure_dir(figures_dir)
    paths = []
    for ext in formats:
        path = figures_dir / f"{stem}.{ext}"
        fig.savefig(path)
        paths.append(path)
    plt.close(fig)
    return paths


def _load_first_json(base: Path, names: tuple[str, ...]) -> dict | None:
    for name in names:
        path = base / name
        if path.exists():
            return load_json(path)
    return None


def _pair_key(mapping: dict, a: str, b: str) -> str | None:
    candidates = (
        f"{a}_vs_{b}",
        f"{b}_vs_{a}",
        f"('{a}', '{b}')",
        f"('{b}', '{a}')",
        f'("{a}", "{b}")',
        f'("{b}", "{a}")',
        f"{a}-{b}",
        f"{b}-{a}",
        f"{a},{b}",
        f"{b},{a}",
    )
    for key in candidates:
        if key in mapping:
            return key
    return None


def _pair_matrix(pairwise: dict[str, float]) -> np.ndarray:
    matrix = np.full((len(DOMAINS), len(DOMAINS)), np.nan, dtype=float)
    np.fill_diagonal(matrix, 1.0)
    for i, a in enumerate(DOMAINS):
        for j, b in enumerate(DOMAINS):
            if i == j:
                continue
            key = _pair_key(pairwise, a, b)
            if key is not None:
                matrix[i, j] = float(pairwise[key])
    return matrix


def _extract_per_layer(data: dict | None) -> dict[str, list[float]]:
    if not data:
        return {}
    flat = data.get("per_layer_mean_t_abs") or data.get("per_layer_mean_abs_t")
    if isinstance(flat, dict):
        return {domain: [float(v) for v in values] for domain, values in flat.items()}
    nested = data.get("per_layer")
    out: dict[str, list[float]] = {}
    if isinstance(nested, dict):
        for domain, payload in nested.items():
            rows = payload.get("layers") or payload.get("per_layer") if isinstance(payload, dict) else None
            if isinstance(rows, list):
                out[domain] = [float(row.get("mean_abs_t", row.get("mean_t", 0.0))) for row in rows]
    return out


def plot_per_layer_selectivity(
    results_dir: Path,
    figures_dir: Path,
    random_results_dir: Path | None = None,
    formats: tuple[str, ...] = ("png", "pdf"),
) -> list[Path]:
    plt = _plt()
    data = _load_first_json(results_dir, ("phase1_localization.json", "phase2_localization.json"))
    random_data = (
        _load_first_json(random_results_dir, ("phase1_localization.json", "phase2_localization.json"))
        if random_results_dir
        else None
    )
    trained = _extract_per_layer(data)
    random = _extract_per_layer(random_data)
    if not trained:
        return []

    panels = [("Trained", trained)]
    if random:
        panels.append(("Random init", random))
    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 4.2), squeeze=False, sharey=True)

    for ax, (title, payload) in zip(axes[0], panels):
        for domain in DOMAINS:
            values = payload.get(domain)
            if values:
                ax.plot(
                    list(range(len(values))),
                    values,
                    color=DOMAIN_COLORS[domain],
                    label=DOMAIN_LABELS[domain],
                    linewidth=2,
                    marker="o",
                    markersize=3,
                )
        ax.set_title(title)
        ax.set_xlabel("Layer")
        ax.grid(alpha=0.2)
    axes[0][0].set_ylabel("Mean |t| in selected dims")
    axes[0][0].legend(frameon=False)
    fig.tight_layout()
    return _save(fig, figures_dir, "fig1_per_layer_selectivity", formats)


def plot_cka_heatmap(
    results_dir: Path,
    figures_dir: Path,
    random_results_dir: Path | None = None,
    formats: tuple[str, ...] = ("png", "pdf"),
) -> list[Path]:
    plt = _plt()
    data = _load_first_json(results_dir, ("phase2_geometry.json", "phase1_geometry.json"))
    random_data = (
        _load_first_json(random_results_dir, ("phase2_geometry.json", "phase1_geometry.json"))
        if random_results_dir
        else None
    )
    if not data or "pairwise_cka" not in data:
        return []
    panels = [("Trained", _pair_matrix(data["pairwise_cka"]))]
    if random_data and "pairwise_cka" in random_data:
        panels.append(("Random init", _pair_matrix(random_data["pairwise_cka"])))

    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.4), squeeze=False)
    image = None
    for ax, (title, matrix) in zip(axes[0], panels):
        image = ax.imshow(matrix, cmap="RdBu_r", vmin=0.0, vmax=1.0, aspect="equal")
        for i in range(len(DOMAINS)):
            for j in range(len(DOMAINS)):
                value = matrix[i, j]
                if not np.isnan(value):
                    ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=9)
        ax.set_title(title)
        ax.set_xticks(range(len(DOMAINS)))
        ax.set_xticklabels([DOMAIN_LABELS[d] for d in DOMAINS], rotation=30, ha="right")
        ax.set_yticks(range(len(DOMAINS)))
        ax.set_yticklabels([DOMAIN_LABELS[d] for d in DOMAINS])
    if image is not None:
        fig.colorbar(image, ax=axes[0].tolist(), label="CKA", shrink=0.75)
    return _save(fig, figures_dir, "fig2_cka_heatmap", formats)


def plot_cka_layer_evolution(
    results_dir: Path,
    figures_dir: Path,
    random_results_dir: Path | None = None,
    formats: tuple[str, ...] = ("png", "pdf"),
) -> list[Path]:
    plt = _plt()
    data = _load_first_json(results_dir, ("phase2_geometry.json", "phase1_geometry.json"))
    random_data = (
        _load_first_json(random_results_dir, ("phase2_geometry.json", "phase1_geometry.json"))
        if random_results_dir
        else None
    )
    trained = _layerwise_payload(data)
    random = _layerwise_payload(random_data)
    if not trained:
        return []

    panels = [("Trained", trained)]
    if random:
        panels.append(("Random init", random))
    pairs = [
        ("language", "reasoning"),
        ("language", "emotion"),
        ("language", "tom"),
        ("reasoning", "emotion"),
        ("reasoning", "tom"),
        ("emotion", "tom"),
    ]
    pair_colors = _plt().cm.tab10(np.linspace(0, 1, len(pairs)))
    fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 4.2), squeeze=False, sharey=True)
    for ax, (title, payload) in zip(axes[0], panels):
        for (a, b), color in zip(pairs, pair_colors):
            key = _pair_key(payload, a, b)
            if key:
                values = [float(v) for v in payload[key]]
                ax.plot(
                    list(range(len(values))),
                    values,
                    color=color,
                    label=f"{DOMAIN_LABELS[a]}-{DOMAIN_LABELS[b]}",
                    linewidth=1.6,
                )
        ax.set_title(title)
        ax.set_xlabel("Layer")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.2)
    axes[0][0].set_ylabel("CKA")
    axes[0][0].legend(frameon=False, ncol=1)
    fig.tight_layout()
    return _save(fig, figures_dir, "fig4_cka_layer_evolution", formats)


def _layerwise_payload(data: dict | None) -> dict[str, list[float]]:
    if not data:
        return {}
    return (
        data.get("layerwise_cka")
        or data.get("layer_evolution_cka")
        or data.get("cka_per_layer")
        or data.get("pairwise_cka_per_layer")
        or {}
    )


def plot_tsne(
    hidden_states_dir: Path,
    figures_dir: Path,
    random_hidden_states_dir: Path | None = None,
    *,
    max_per_domain: int = 250,
    formats: tuple[str, ...] = ("png", "pdf"),
) -> list[Path]:
    plt = _plt()
    try:
        from sklearn.manifold import TSNE
    except ImportError:
        return []

    trained = _tsne_panel(hidden_states_dir, TSNE, max_per_domain)
    if trained is None:
        return []
    panels = [("Trained", *trained)]
    if random_hidden_states_dir:
        random = _tsne_panel(random_hidden_states_dir, TSNE, max_per_domain)
        if random is not None:
            panels.append(("Random init", *random))

    fig, axes = plt.subplots(1, len(panels), figsize=(5.8 * len(panels), 5.0), squeeze=False)
    for ax, (title, coords, labels) in zip(axes[0], panels):
        labels = np.asarray(labels)
        for domain in DOMAINS:
            mask = labels == domain
            if np.any(mask):
                ax.scatter(
                    coords[mask, 0],
                    coords[mask, 1],
                    c=DOMAIN_COLORS[domain],
                    label=DOMAIN_LABELS[domain],
                    s=10,
                    alpha=0.65,
                    edgecolors="none",
                )
        ax.set_title(title)
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.legend(frameon=False, markerscale=2)
    fig.tight_layout()
    return _save(fig, figures_dir, "fig3_tsne", formats)


def _tsne_panel(hidden_states_dir: Path, tsne_cls: Any, max_per_domain: int) -> tuple[np.ndarray, list[str]] | None:
    arrays = []
    labels: list[str] = []
    for domain in DOMAINS:
        path = hidden_states_dir / f"{domain}_hidden_states.npy"
        if not path.exists():
            return None
        hs = np.load(path)
        n = min(max_per_domain, hs.shape[0])
        arrays.append(hs[:n, -1, :].astype(np.float32))
        labels.extend([domain] * n)
    x = np.concatenate(arrays, axis=0)
    if x.shape[0] < 8:
        return None
    x -= x.mean(axis=0, keepdims=True)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    norm[norm < 1e-8] = 1.0
    x /= norm
    perplexity = min(30, max(2, (x.shape[0] - 1) // 3))
    kwargs = {"n_components": 2, "perplexity": perplexity, "init": "pca", "random_state": 42}
    try:
        coords = tsne_cls(**kwargs, max_iter=1000).fit_transform(x)
    except TypeError:
        coords = tsne_cls(**kwargs, n_iter=1000).fit_transform(x)
    return coords, labels


def plot_rsa_summary(
    results_dir: Path,
    figures_dir: Path,
    formats: tuple[str, ...] = ("png", "pdf"),
) -> list[Path]:
    plt = _plt()
    rsa_path = results_dir / "phase3_rsa.json"
    if not rsa_path.exists():
        return []
    rsa = load_json(rsa_path)
    layerwise = rsa.get("layerwise", [])
    if not layerwise:
        return []
    layers = [int(row["layer"]) for row in layerwise]
    values = [float(row["rsa_spearman"]) for row in layerwise]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.plot(layers, values, color="#4c78a8", marker="o", markersize=3, linewidth=1.8)
    target = rsa.get("target_layer", {})
    if target:
        ax.scatter(
            [int(target["layer"])],
            [float(target["rsa_spearman"])],
            color="#d62728",
            s=42,
            zorder=3,
            label="target layer",
        )
        p_value = target.get("p_value_greater")
        if p_value is not None:
            ax.text(
                0.98,
                0.92,
                f"target rho = {float(target['rsa_spearman']):.3f}, p = {float(p_value):.3g}",
                transform=ax.transAxes,
                ha="right",
            )
        ax.legend(frameon=False)
    ax.axhline(0, color="black", linestyle=":", linewidth=0.8)
    ax.set_xlabel("Layer")
    ax.set_ylabel("RSA Spearman rho")
    ax.set_title("Analysis-sample domain RSA")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return _save(fig, figures_dir, "fig_phase3_rsa", formats)


def plot_connectivity(
    results_dir: Path,
    figures_dir: Path,
    formats: tuple[str, ...] = ("png", "pdf"),
) -> list[Path]:
    plt = _plt()
    matrix_path = results_dir / "connectivity_matrix.npy"
    conn_path = results_dir / "phase3_connectivity.json"
    if not matrix_path.exists() or not conn_path.exists():
        return []
    matrix = np.load(matrix_path)
    conn = load_json(conn_path)
    labels = [tuple(label) for label in conn.get("neuron_labels", [])]
    order = sorted(range(len(labels)), key=lambda idx: (DOMAINS.index(labels[idx][0]), labels[idx][1]))
    matrix = matrix[np.ix_(order, order)]
    labels = [labels[idx] for idx in order]

    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    image = ax.imshow(np.abs(matrix), cmap="viridis", aspect="auto")
    starts = []
    for domain in DOMAINS:
        domain_positions = [i for i, label in enumerate(labels) if label[0] == domain]
        if domain_positions:
            starts.append((domain, min(domain_positions), max(domain_positions)))
    centers = [(lo + hi) / 2 for _, lo, hi in starts]
    ax.set_xticks(centers)
    ax.set_xticklabels([DOMAIN_LABELS[d] for d, _, _ in starts], rotation=30, ha="right")
    ax.set_yticks(centers)
    ax.set_yticklabels([DOMAIN_LABELS[d] for d, _, _ in starts])
    for _, lo, _ in starts[1:]:
        ax.axhline(lo - 0.5, color="white", linewidth=0.8)
        ax.axvline(lo - 0.5, color="white", linewidth=0.8)
    ax.set_title("Selected-dimension co-activation")
    fig.colorbar(image, ax=ax, label="|correlation|", shrink=0.8)
    fig.tight_layout()
    return _save(fig, figures_dir, "fig_connectivity_matrix", formats)


def plot_topology_summary(
    results_dir: Path,
    figures_dir: Path,
    formats: tuple[str, ...] = ("png", "pdf"),
) -> list[Path]:
    plt = _plt()
    topo_path = results_dir / "phase3_topology.json"
    if not topo_path.exists():
        return []
    topo = load_json(topo_path)
    scores = topo.get("brain_likeness", {}).get("component_scores", {})
    if not scores:
        return []
    labels = list(scores)
    values = [float(scores[key]) for key in labels]
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    ax.bar(labels, values, color="#4c78a8")
    ax.set_ylim(0, max(1.0, max(values) * 1.15))
    ax.set_ylabel("Score")
    ax.set_title("Topology summary")
    ax.tick_params(axis="x", rotation=25)
    composite = topo.get("brain_likeness", {}).get("composite_score")
    if composite is not None:
        ax.text(0.98, 0.92, f"composite = {float(composite):.2f}", transform=ax.transAxes, ha="right")
    fig.tight_layout()
    return _save(fig, figures_dir, "fig_topology_summary", formats)


def plot_ablation_sweep(
    results_dir: Path,
    figures_dir: Path,
    random_results_dir: Path | None = None,
    formats: tuple[str, ...] = ("png", "pdf"),
) -> list[Path]:
    plt = _plt()
    exp = _load_first_json(results_dir / "causal_validation", ("exp1_sweep.json",))
    if not exp:
        return []
    exp_random = (
        _load_first_json(random_results_dir / "causal_validation", ("exp1_sweep.json",))
        if random_results_dir
        else None
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), squeeze=False)
    wrote_any = False
    for ax, domain in zip(axes.ravel(), DOMAINS):
        curves = _ablation_curves(exp, domain)
        if not curves:
            ax.set_visible(False)
            continue
        wrote_any = True
        ks, specific, random_mean, random_lo, random_hi, anti = curves
        color = DOMAIN_COLORS[domain]
        ax.plot(ks, specific, "o-", color=color, linewidth=2, label="specific")
        if anti and not np.all(np.isnan(anti)):
            ax.plot(ks, anti, "s--", color=color, alpha=0.45, label="anti")
        if random_mean and not np.all(np.isnan(random_mean)):
            ax.plot(ks, random_mean, "-", color="0.35", linewidth=1.1, label="random")
            ax.fill_between(ks, random_lo, random_hi, color="0.5", alpha=0.2)
        if exp_random:
            random_curves = _ablation_curves(exp_random, domain)
            if random_curves:
                ax.plot(random_curves[0], random_curves[1], ":", color=color, label="random model")
        ax.set_xscale("log")
        ax.set_title(DOMAIN_LABELS[domain])
        ax.set_xlabel("k")
        ax.set_ylabel("Delta loss")
        ax.axhline(0, color="black", linestyle=":", linewidth=0.7)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)
    if not wrote_any:
        plt.close(fig)
        return []
    fig.tight_layout()
    return _save(fig, figures_dir, "fig5_ablation_sweep", formats)


def _ablation_curves(exp: dict, domain: str) -> tuple[list[int], list[float], list[float], list[float], list[float], list[float]] | None:
    payload = exp.get(domain)
    if not isinstance(payload, dict):
        return None
    sweep = payload.get("sweep")
    if not isinstance(sweep, dict):
        return None
    baseline = _baseline_loss(payload, domain)
    ks = sorted(int(k) for k in sweep)
    specific: list[float] = []
    random_mean: list[float] = []
    random_lo: list[float] = []
    random_hi: list[float] = []
    anti: list[float] = []
    for k in ks:
        row = sweep[str(k)]
        specific.append(_nested_loss(row.get("domain_specific"), domain, fallback=baseline) - baseline)
        anti_value = _nested_loss(row.get("anti_selective"), domain, fallback=np.nan)
        anti.append(anti_value - baseline if not np.isnan(anti_value) else np.nan)
        random_runs = []
        for run in row.get("random_runs", []):
            loss = _nested_loss(run, domain, fallback=np.nan)
            if not np.isnan(loss):
                random_runs.append(loss - baseline)
        if random_runs:
            random_mean.append(float(np.mean(random_runs)))
            random_lo.append(float(np.percentile(random_runs, 2.5)))
            random_hi.append(float(np.percentile(random_runs, 97.5)))
        else:
            random_mean.append(np.nan)
            random_lo.append(np.nan)
            random_hi.append(np.nan)
    return ks, specific, random_mean, random_lo, random_hi, anti


def _baseline_loss(payload: dict, domain: str) -> float:
    return _nested_loss(payload.get("baseline"), domain, fallback=0.0)


def _nested_loss(payload: Any, domain: str, fallback: float) -> float:
    if not isinstance(payload, dict):
        return fallback
    row = payload.get(domain)
    if isinstance(row, dict):
        return float(row.get("loss", fallback))
    if isinstance(row, (int, float)):
        return float(row)
    return fallback


def plot_steering(
    results_dir: Path,
    figures_dir: Path,
    random_results_dir: Path | None = None,
    formats: tuple[str, ...] = ("png", "pdf"),
) -> list[Path]:
    plt = _plt()
    exp = _load_first_json(results_dir / "causal_validation", ("exp5_steering.json",))
    if not exp:
        return []
    exp_random = (
        _load_first_json(random_results_dir / "causal_validation", ("exp5_steering.json",))
        if random_results_dir
        else None
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), squeeze=False)
    wrote_any = False
    for ax, domain in zip(axes.ravel(), DOMAINS):
        curve = _steering_curve(exp, domain)
        if curve is None:
            ax.set_visible(False)
            continue
        wrote_any = True
        alphas, losses = curve
        ax.plot(alphas, losses, "o-", color=DOMAIN_COLORS[domain], linewidth=2, label="trained")
        if exp_random:
            random_curve = _steering_curve(exp_random, domain)
            if random_curve:
                ax.plot(random_curve[0], random_curve[1], ":", color=DOMAIN_COLORS[domain], label="random model")
        ax.axvline(0, color="black", linestyle=":", linewidth=0.7)
        ax.set_title(DOMAIN_LABELS[domain])
        ax.set_xlabel("alpha")
        ax.set_ylabel("Self-domain loss")
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)
    if not wrote_any:
        plt.close(fig)
        return []
    fig.tight_layout()
    return _save(fig, figures_dir, "fig6_steering", formats)


def _steering_curve(exp: dict, domain: str) -> tuple[list[float], list[float]] | None:
    payload = exp.get(domain)
    if not isinstance(payload, dict):
        return None
    rows = []
    for key, value in payload.items():
        try:
            alpha = float(key)
        except ValueError:
            continue
        loss = _nested_loss(value, domain, fallback=np.nan)
        if not np.isnan(loss):
            rows.append((alpha, loss))
    if not rows:
        return None
    rows.sort(key=lambda row: row[0])
    return [row[0] for row in rows], [row[1] for row in rows]
