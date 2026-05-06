from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from brainlike_eval.io import ensure_dir, load_json
from brainlike_eval.phases.substrates import build_validated_substrates
from brainlike_eval.summary import summarize_run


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
FAMILY_COLORS = {
    "Qwen2.5": "#2f6f8f",
    "Llama-3.2": "#b96d2d",
    "Llama": "#8f4f63",
    "Gemma": "#6c757d",
}
SEQUENTIAL_CMAP = "cividis"
OVERLAP_CMAP = "Blues"
SIGNED_CMAP = "RdBu_r"
PAIR_LABELS = {
    "language_vs_reasoning": "Language-Reasoning",
    "language_vs_tom": "Language-ToM",
    "reasoning_vs_tom": "Reasoning-ToM",
    "language_vs_emotion": "Language-Emotion",
    "reasoning_vs_emotion": "Reasoning-Emotion",
    "emotion_vs_tom": "Emotion-ToM",
}


@dataclass(frozen=True)
class AggregateRun:
    name: str
    family: str
    size_b: float
    instruct: bool
    results_dir: Path
    cka: dict[str, float]
    cka_mean: float | None
    rsa_rho: float | None
    rsa_between_within: float | None
    pass_counts: dict[str, dict[str, int]]
    adaptive: dict[str, dict[str, dict[str, float | int | None]]]
    validated_iou: dict[str, dict[str, float]]

    @property
    def variant(self) -> str:
        return "instruct" if self.instruct else "base"

    @property
    def label(self) -> str:
        family = {
            "Qwen2.5": "Qwen",
            "Llama-3.2": "L3.2",
            "Llama": "L3.1",
            "Gemma": "Gemma",
        }.get(self.family, self.family)
        size = f"{self.size_b:g}B" if np.isfinite(self.size_b) else self.name
        return f"{family} {size}-I" if self.instruct else f"{family} {size}"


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


def generate_aggregate_figures(
    results_root: str | Path,
    figures_dir: str | Path,
    *,
    pattern: str = "*_n500_prontoqa_bigtom",
    model_prefix: str | None = None,
    require_dim: bool = False,
    p_threshold: float = 0.001,
    formats: tuple[str, ...] = ("png", "pdf"),
) -> list[Path]:
    results_root = Path(results_root)
    figures_dir = ensure_dir(figures_dir)
    runs = collect_aggregate_runs(
        results_root,
        pattern=pattern,
        model_prefix=model_prefix,
        require_dim=require_dim,
        p_threshold=p_threshold,
    )
    runs = [run for run in runs if _run_has_aggregate_signal(run)]
    if not runs:
        return []

    written: list[Path] = []
    written.append(write_aggregate_metrics_csv(runs, figures_dir / "aggregate_metrics.csv"))
    written.extend(plot_aggregate_cka_scaling(runs, figures_dir, formats))
    written.extend(plot_aggregate_validated_iou(runs, figures_dir, formats))
    written.extend(plot_aggregate_adaptive_target_effect(runs, figures_dir, formats))
    written.extend(plot_aggregate_adaptive_specialization(runs, figures_dir, formats))
    written.extend(plot_aggregate_localizer_comparison(runs, figures_dir, formats))
    written.extend(plot_aggregate_adaptive_k_map(runs, figures_dir, formats))
    return written


def collect_aggregate_runs(
    results_root: str | Path,
    *,
    pattern: str = "*_n500_prontoqa_bigtom",
    model_prefix: str | None = None,
    require_dim: bool = False,
    p_threshold: float = 0.001,
) -> list[AggregateRun]:
    root = Path(results_root)
    runs: list[AggregateRun] = []
    for results_dir in sorted(root.glob(pattern)):
        if not results_dir.is_dir():
            continue
        name = results_dir.name.split("_n", 1)[0]
        if model_prefix and not name.startswith(model_prefix):
            continue
        if require_dim and not (results_dir / "causal_validation_dim" / "cross_task_matrix.json").exists():
            continue
        summary = summarize_run(results_dir)
        cka = {
            key: float(value)
            for key, value in summary.get("pairwise_cka", {}).items()
            if isinstance(value, (int, float))
        }
        cka_values = list(cka.values())
        cka_mean = float(np.mean(cka_values)) if cka_values else None
        rsa = summary.get("rsa_target", {})
        pass_counts = {
            method: _domain_pass_counts(summary, method, p_threshold=p_threshold)
            for method in ("t_test", "dim")
        }
        validated = _load_or_build_validated(results_dir)
        adaptive = _adaptive_from_validated(validated) or {
            method: _adaptive_domain_summaries(summary, method)
            for method in ("t_test", "dim")
        }
        validated_iou = _validated_iou(validated)
        family, size_b, instruct = _parse_model_metadata(name)
        runs.append(
            AggregateRun(
                name=name,
                family=family,
                size_b=size_b,
                instruct=instruct,
                results_dir=results_dir,
                cka=cka,
                cka_mean=cka_mean,
                rsa_rho=_optional_float(rsa.get("rsa_spearman")),
                rsa_between_within=_optional_float(rsa.get("between_minus_within")),
                pass_counts=pass_counts,
                adaptive=adaptive,
                validated_iou=validated_iou,
            )
        )
    runs.sort(key=lambda run: (run.family, run.size_b, run.instruct, run.name))
    return runs


def write_aggregate_metrics_csv(runs: list[AggregateRun], path: Path) -> Path:
    ensure_dir(path.parent)
    pair_keys = sorted({key for run in runs for key in run.cka})
    fieldnames = [
        "model",
        "family",
        "size_b",
        "variant",
        "results_dir",
        "cka_mean",
        *pair_keys,
        "rsa_rho",
        "rsa_between_within",
        "pass_t_test_total",
        "pass_dim_total",
        "validated_iou_t_test_mean",
        "validated_iou_t_test_max",
        "validated_iou_dim_mean",
        "validated_iou_dim_max",
        "validated_iou_ttest_dim_mean",
        "validated_iou_ttest_dim_max",
        *[f"pass_t_test_{domain}" for domain in DOMAINS],
        *[f"pass_dim_{domain}" for domain in DOMAINS],
        *[
            f"adaptive_{method}_{domain}_{field}"
            for method in ("t_test", "dim")
            for domain in DOMAINS
            for field in ("k", "target_effect", "ic", "ic_p")
        ],
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for run in runs:
            row = {
                "model": run.name,
                "family": run.family,
                "size_b": run.size_b,
                "variant": run.variant,
                "results_dir": str(run.results_dir),
                "cka_mean": run.cka_mean,
                "rsa_rho": run.rsa_rho,
                "rsa_between_within": run.rsa_between_within,
                "pass_t_test_total": _total_pass_count(run, "t_test"),
                "pass_dim_total": _total_pass_count(run, "dim"),
                "validated_iou_t_test_mean": _mean_dict(run.validated_iou.get("t_test_pairwise", {})),
                "validated_iou_t_test_max": _max_dict(run.validated_iou.get("t_test_pairwise", {})),
                "validated_iou_dim_mean": _mean_dict(run.validated_iou.get("dim_pairwise", {})),
                "validated_iou_dim_max": _max_dict(run.validated_iou.get("dim_pairwise", {})),
                "validated_iou_ttest_dim_mean": _mean_dict(run.validated_iou.get("cross_method", {})),
                "validated_iou_ttest_dim_max": _max_dict(run.validated_iou.get("cross_method", {})),
            }
            row.update({key: run.cka.get(key) for key in pair_keys})
            row.update({f"pass_t_test_{domain}": run.pass_counts["t_test"].get(domain, 0) for domain in DOMAINS})
            row.update({f"pass_dim_{domain}": run.pass_counts["dim"].get(domain, 0) for domain in DOMAINS})
            for method in ("t_test", "dim"):
                for domain in DOMAINS:
                    payload = run.adaptive.get(method, {}).get(domain, {})
                    for field in ("k", "target_effect", "ic", "ic_p"):
                        row[f"adaptive_{method}_{domain}_{field}"] = payload.get(field)
            writer.writerow(row)
    return path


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

    finite_off_diag = []
    for _, matrix in panels:
        off_diag = matrix.copy()
        np.fill_diagonal(off_diag, np.nan)
        finite_off_diag.extend(off_diag[np.isfinite(off_diag)].tolist())
    vmax = max(0.16, float(np.max(finite_off_diag))) if finite_off_diag else 1.0

    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.4), squeeze=False)
    image = None
    for ax, (title, matrix) in zip(axes[0], panels):
        plot_matrix = matrix.copy()
        np.fill_diagonal(plot_matrix, np.nan)
        cmap = _colormap_with_bad(plt, SEQUENTIAL_CMAP, "#f1f3f5")
        image = ax.imshow(plot_matrix, cmap=cmap, vmin=0.0, vmax=vmax, aspect="equal")
        for i in range(len(DOMAINS)):
            for j in range(len(DOMAINS)):
                value = matrix[i, j]
                if not np.isnan(value):
                    text = "1.00" if i == j else f"{value:.2f}"
                    color = "#6a737d" if i == j else _contrast_text_color(image, value)
                    ax.text(j, i, text, ha="center", va="center", fontsize=9, color=color)
        ax.set_title(title)
        ax.set_xticks(range(len(DOMAINS)))
        ax.set_xticklabels([DOMAIN_LABELS[d] for d in DOMAINS], rotation=30, ha="right")
        ax.set_yticks(range(len(DOMAINS)))
        ax.set_yticklabels([DOMAIN_LABELS[d] for d in DOMAINS])
    if image is not None:
        fig.colorbar(image, ax=axes[0].tolist(), label="CKA", shrink=0.75, pad=0.035)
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
    image = ax.imshow(np.abs(matrix), cmap=SEQUENTIAL_CMAP, aspect="auto")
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


def plot_aggregate_cka_scaling(
    runs: list[AggregateRun],
    figures_dir: Path,
    formats: tuple[str, ...] = ("png", "pdf"),
) -> list[Path]:
    plt = _plt()
    from matplotlib.ticker import FuncFormatter

    metrics = [
        ("cka_mean", "Mean pairwise CKA"),
        ("language_vs_tom", "Language-ToM CKA"),
        ("language_vs_reasoning", "Language-Reasoning CKA"),
        ("emotion_vs_tom", "Emotion-ToM CKA"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.4), squeeze=False)
    for ax, (metric, title) in zip(axes.ravel(), metrics):
        for family, variant, group in _aggregate_groups(runs):
            xs: list[float] = []
            ys: list[float] = []
            for run in group:
                value = run.cka_mean if metric == "cka_mean" else _pair_value(run.cka, metric)
                if value is None or not np.isfinite(run.size_b):
                    continue
                xs.append(run.size_b)
                ys.append(value)
            if not xs:
                continue
            ax.plot(
                xs,
                ys,
                marker="^" if variant == "instruct" else "o",
                linewidth=2,
                color=_family_color(family),
                linestyle="--" if variant == "instruct" else "-",
                label=f"{family} {variant}",
            )
        ax.set_title(title)
        ax.set_xlabel("Model size (B parameters)")
        ax.set_ylabel("CKA")
        ax.set_xscale("log")
        ax.set_xticks(_finite_sizes(runs))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.grid(alpha=0.25)
    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.01),
            ncol=min(4, len(handles)),
            frameon=False,
        )
    fig.suptitle("Cross-domain representation coupling across models", y=0.98)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.15, hspace=0.45, wspace=0.26)
    return _save(fig, figures_dir, "aggregate_cka_scaling", formats)


def plot_aggregate_validated_iou(
    runs: list[AggregateRun],
    figures_dir: Path,
    formats: tuple[str, ...] = ("png", "pdf"),
) -> list[Path]:
    plt = _plt()
    from matplotlib.ticker import FuncFormatter

    fig, ax = plt.subplots(figsize=(9.8, 4.8))
    series = [
        ("t_test_pairwise", "t-test domain overlap", "#4c78a8", "-"),
        ("dim_pairwise", "DiM domain overlap", "#72b7b2", "-"),
        ("cross_method", "t-test vs DiM same-domain", "#f58518", "--"),
    ]
    for key, label, color, linestyle in series:
        for family, variant, group in _aggregate_groups(runs):
            xs: list[float] = []
            ys: list[float] = []
            for run in group:
                value = _mean_dict(run.validated_iou.get(key, {}))
                if value is None or not np.isfinite(run.size_b):
                    continue
                xs.append(run.size_b)
                ys.append(value)
            if not xs:
                continue
            variant_suffix = " I" if variant == "instruct" else ""
            ax.plot(
                xs,
                ys,
                marker="o",
                linewidth=2,
                color=color,
                linestyle="--" if variant == "instruct" else linestyle,
                label=f"{label}{variant_suffix}",
            )
    ax.set_title("Validated-substrate overlap at adaptive k")
    ax.set_xlabel("Model size (B parameters)")
    ax.set_ylabel("Mean IoU")
    ax.set_xscale("log")
    ax.set_xticks(_finite_sizes(runs))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    if unique:
        ax.legend(unique.values(), unique.keys(), frameon=False, ncol=2, loc="upper left")
    fig.tight_layout()
    return _save(fig, figures_dir, "aggregate_validated_iou", formats)


def plot_aggregate_adaptive_target_effect(
    runs: list[AggregateRun],
    figures_dir: Path,
    formats: tuple[str, ...] = ("png", "pdf"),
) -> list[Path]:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=_aggregate_heatmap_size(runs), squeeze=False)
    matrices = {
        method: _adaptive_matrix(runs, method, "target_effect")
        for method in ("t_test", "dim")
    }
    vmax = _symmetric_limit([matrix for matrix in matrices.values()])
    image = None
    for ax, method in zip(axes[0], ("t_test", "dim")):
        matrix = matrices[method]
        image = ax.imshow(
            matrix,
            cmap=SIGNED_CMAP,
            norm=_two_slope_norm(-vmax, vmax),
            aspect="auto",
        )
        _annotate_adaptive_heatmap(ax, matrix, _adaptive_k_matrix(runs, method), image=image, value_fmt="{:.2f}")
        ax.set_title(f"{_method_label(method)} localizer")
        _style_adaptive_heatmap_axis(ax, runs, show_y=method == "t_test")
    if image is not None:
        _add_bottom_colorbar(fig, image, "Best target effect above random")
    fig.suptitle("Functional target effect at adaptive k*", y=0.98)
    fig.subplots_adjust(bottom=0.27, left=0.09, right=0.98, top=0.86, wspace=0.18)
    return _save(fig, figures_dir, "aggregate_adaptive_target_effect", formats)


def plot_aggregate_adaptive_specialization(
    runs: list[AggregateRun],
    figures_dir: Path,
    formats: tuple[str, ...] = ("png", "pdf"),
) -> list[Path]:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=_aggregate_heatmap_size(runs), squeeze=False)
    matrices = {
        method: _adaptive_matrix(runs, method, "ic")
        for method in ("t_test", "dim")
    }
    vmax = _symmetric_limit([matrix for matrix in matrices.values()])
    image = None
    for ax, method in zip(axes[0], ("t_test", "dim")):
        matrix = matrices[method]
        image = ax.imshow(
            matrix,
            cmap=SIGNED_CMAP,
            norm=_two_slope_norm(-vmax, vmax),
            aspect="auto",
        )
        _annotate_adaptive_heatmap(ax, matrix, _adaptive_k_matrix(runs, method), image=image, value_fmt="{:.2f}")
        ax.set_title(f"{_method_label(method)} localizer")
        _style_adaptive_heatmap_axis(ax, runs, show_y=method == "t_test")
    if image is not None:
        _add_bottom_colorbar(fig, image, "IC at target-effect k")
    fig.suptitle("Interaction contrast at adaptive k*", y=0.98)
    fig.subplots_adjust(bottom=0.27, left=0.09, right=0.98, top=0.86, wspace=0.18)
    return _save(fig, figures_dir, "aggregate_adaptive_specialization", formats)


def plot_aggregate_localizer_comparison(
    runs: list[AggregateRun],
    figures_dir: Path,
    formats: tuple[str, ...] = ("png", "pdf"),
) -> list[Path]:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), squeeze=False)
    panels = [
        ("target_effect", "Functional effect above random", "Best target effect"),
        ("ic", "Specialization at same k", "IC at k*"),
    ]
    for ax, (field, title, label) in zip(axes[0], panels):
        xs: list[float] = []
        ys: list[float] = []
        colors: list[str] = []
        for run in runs:
            for domain in DOMAINS:
                x = _adaptive_value(run, "t_test", domain, field)
                y = _adaptive_value(run, "dim", domain, field)
                if x is None or y is None:
                    continue
                xs.append(float(x))
                ys.append(float(y))
                colors.append(DOMAIN_COLORS[domain])
        if xs and ys:
            lim = _scatter_limit(xs, ys)
            ax.plot([-lim, lim], [-lim, lim], color="#8a96a3", linewidth=1.1, linestyle="--")
            ax.scatter(xs, ys, c=colors, s=38, alpha=0.78, edgecolors="white", linewidth=0.6)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
        ax.axhline(0, color="#D8E0E8", linewidth=0.9)
        ax.axvline(0, color="#D8E0E8", linewidth=0.9)
        ax.set_title(title)
        ax.set_xlabel(f"t-test {label}")
        ax.set_ylabel(f"DiM {label}")
        ax.grid(alpha=0.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=DOMAIN_COLORS[d], label=DOMAIN_LABELS[d], markersize=7)
        for d in DOMAINS
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=4,
        frameon=False,
    )
    fig.suptitle("Do the two localizers find the same causal signal?", y=0.98)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.80, bottom=0.20, wspace=0.25)
    return _save(fig, figures_dir, "aggregate_localizer_comparison", formats)


def plot_aggregate_adaptive_k_map(
    runs: list[AggregateRun],
    figures_dir: Path,
    formats: tuple[str, ...] = ("png", "pdf"),
) -> list[Path]:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=_aggregate_heatmap_size(runs), squeeze=False)
    matrices = {
        method: _adaptive_k_matrix(runs, method)
        for method in ("t_test", "dim")
    }
    finite = np.concatenate([matrix[np.isfinite(matrix)] for matrix in matrices.values()])
    if finite.size:
        vmin = float(np.log10(max(1.0, finite.min())))
        vmax = float(np.log10(max(1.0, finite.max())))
    else:
        vmin, vmax = 0.0, 1.0
    image = None
    for ax, method in zip(axes[0], ("t_test", "dim")):
        k_matrix = matrices[method]
        plot_matrix = np.full_like(k_matrix, np.nan, dtype=float)
        mask = np.isfinite(k_matrix) & (k_matrix > 0)
        plot_matrix[mask] = np.log10(k_matrix[mask])
        image = ax.imshow(plot_matrix, cmap=SEQUENTIAL_CMAP, vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(k_matrix.shape[0]):
            for j in range(k_matrix.shape[1]):
                if np.isfinite(k_matrix[i, j]):
                    ax.text(
                        j,
                        i,
                        f"{int(k_matrix[i, j])}",
                        ha="center",
                        va="center",
                        fontsize=6.8 if k_matrix.shape[0] > 12 else 8,
                        color=_contrast_text_color(image, plot_matrix[i, j]),
                    )
        ax.set_title(f"{_method_label(method)} localizer")
        _style_adaptive_heatmap_axis(ax, runs, show_y=method == "t_test")
    if image is not None:
        _add_bottom_colorbar(fig, image, "log10(k*)")
    fig.suptitle("Selected adaptive k*", y=0.98)
    fig.subplots_adjust(bottom=0.27, left=0.09, right=0.98, top=0.86, wspace=0.18)
    return _save(fig, figures_dir, "aggregate_adaptive_k_map", formats)


def _parse_model_metadata(name: str) -> tuple[str, float, bool]:
    lower = name.lower()
    instruct = "instruct" in lower or lower.endswith("-it") or "-it-" in lower
    size_match = re.search(r"(\d+(?:\.\d+)?)B", name, flags=re.IGNORECASE)
    size_b = float(size_match.group(1)) if size_match else float("nan")
    if name.startswith("Qwen2.5"):
        family = "Qwen2.5"
    elif name.startswith("Llama-3.2"):
        family = "Llama-3.2"
    elif name.startswith("Llama"):
        family = "Llama"
    elif name.startswith("gemma") or name.startswith("Gemma"):
        family = "Gemma"
    else:
        family = name.split("-", 1)[0]
    return family, size_b, instruct


def _load_or_build_validated(results_dir: Path) -> dict:
    path = results_dir / "validated_substrates.json"
    if path.exists():
        return load_json(path)
    try:
        return build_validated_substrates(results_dir, methods=("t_test", "dim"), write=False)
    except (FileNotFoundError, KeyError, ValueError):
        return {}


def _adaptive_from_validated(validated: dict) -> dict[str, dict[str, dict[str, float | int | None]]]:
    out: dict[str, dict[str, dict[str, float | int | None]]] = {}
    for method, payload in validated.get("methods", {}).items():
        out[method] = {}
        for domain, row in payload.get("domains", {}).items():
            out[method][domain] = {
                "k": row.get("k"),
                "target_effect": row.get("target_effect"),
                "self_delta": row.get("self_delta"),
                "random_delta": row.get("random_delta"),
                "ic": row.get("ic"),
                "ic_p": row.get("ic_p"),
                "sigma_self": row.get("sigma_self"),
            }
    return out


def _validated_iou(validated: dict) -> dict[str, dict[str, float]]:
    methods = validated.get("methods", {})
    return {
        "t_test_pairwise": methods.get("t_test", {}).get("pairwise_iou", {}),
        "dim_pairwise": methods.get("dim", {}).get("pairwise_iou", {}),
        "cross_method": validated.get("cross_method_iou", {}),
    }


def _domain_pass_counts(summary: dict, method: str, *, p_threshold: float) -> dict[str, int]:
    counts = {domain: 0 for domain in DOMAINS}
    ic = summary.get("phase4_causal", {}).get(method, {}).get("interaction_contrast", {})
    for row in ic.values():
        values = row.get("IC", {})
        pvalues = row.get("IC_pvalue_permutation", {})
        for domain in DOMAINS:
            value = values.get(domain)
            pvalue = pvalues.get(domain)
            if (
                isinstance(value, (int, float))
                and isinstance(pvalue, (int, float))
                and float(value) > 0
                and float(pvalue) < p_threshold
            ):
                counts[domain] += 1
    return counts


def _adaptive_domain_summaries(summary: dict, method: str) -> dict[str, dict[str, float | int | None]]:
    out: dict[str, dict[str, float | int | None]] = {}
    causal = summary.get("phase4_causal", {}).get(method, {})
    ablation = causal.get("ablation_self_vs_random", {})
    ic = causal.get("interaction_contrast", {})
    for domain in DOMAINS:
        by_k = ablation.get(domain, {}).get("by_k", {})
        best_k: str | None = None
        best_effect: float | None = None
        for k, row in by_k.items():
            value = row.get("self_minus_random")
            if not isinstance(value, (int, float)):
                continue
            value = float(value)
            if best_effect is None or value > best_effect:
                best_effect = value
                best_k = str(k)
        if best_k is None:
            out[domain] = {
                "k": None,
                "target_effect": None,
                "self_delta": None,
                "random_delta": None,
                "ic": None,
                "ic_p": None,
            }
            continue
        row = by_k.get(best_k, {})
        ic_row = ic.get(best_k, {})
        out[domain] = {
            "k": int(best_k),
            "target_effect": best_effect,
            "self_delta": _optional_float(row.get("self_delta")),
            "random_delta": _optional_float(row.get("random_delta")),
            "ic": _optional_float(ic_row.get("IC", {}).get(domain)),
            "ic_p": _optional_float(ic_row.get("IC_pvalue_permutation", {}).get(domain)),
        }
    return out


def _total_pass_count(run: AggregateRun, method: str) -> int:
    return int(sum(run.pass_counts.get(method, {}).values()))


def _mean_dict(values: dict[str, float]) -> float | None:
    nums = [float(value) for value in values.values() if isinstance(value, (int, float))]
    return float(np.mean(nums)) if nums else None


def _max_dict(values: dict[str, float]) -> float | None:
    nums = [float(value) for value in values.values() if isinstance(value, (int, float))]
    return float(np.max(nums)) if nums else None


def _optional_float(value: object) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _nan_if_none(value: float | None) -> float:
    return float("nan") if value is None else float(value)


def _pair_value(pairwise: dict[str, float], key: str) -> float | None:
    if key in pairwise:
        return float(pairwise[key])
    left, _, right = key.partition("_vs_")
    reverse = f"{right}_vs_{left}"
    if reverse in pairwise:
        return float(pairwise[reverse])
    return None


def _run_has_aggregate_signal(run: AggregateRun) -> bool:
    if run.cka_mean is not None or run.rsa_rho is not None:
        return True
    for method in ("t_test", "dim"):
        for domain in DOMAINS:
            if _adaptive_value(run, method, domain, "target_effect") is not None:
                return True
    return False


def _aggregate_groups(runs: list[AggregateRun]) -> list[tuple[str, str, list[AggregateRun]]]:
    groups: dict[tuple[str, str], list[AggregateRun]] = {}
    for run in runs:
        if not np.isfinite(run.size_b):
            continue
        groups.setdefault((run.family, run.variant), []).append(run)
    out = []
    for (family, variant), group in sorted(groups.items()):
        out.append((family, variant, sorted(group, key=lambda run: run.size_b)))
    return out


def _family_color(family: str) -> str:
    return FAMILY_COLORS.get(family, "#4c78a8")


def _finite_sizes(runs: list[AggregateRun]) -> list[float]:
    sizes = sorted({run.size_b for run in runs if np.isfinite(run.size_b)})
    return sizes or [1.0]


def _adaptive_value(run: AggregateRun, method: str, domain: str, field: str) -> float | int | None:
    value = run.adaptive.get(method, {}).get(domain, {}).get(field)
    if isinstance(value, (int, float)):
        return value
    return None


def _adaptive_matrix(runs: list[AggregateRun], method: str, field: str) -> np.ndarray:
    matrix = np.full((len(runs), len(DOMAINS)), np.nan, dtype=float)
    for i, run in enumerate(runs):
        for j, domain in enumerate(DOMAINS):
            value = _adaptive_value(run, method, domain, field)
            if value is not None:
                matrix[i, j] = float(value)
    return matrix


def _adaptive_k_matrix(runs: list[AggregateRun], method: str) -> np.ndarray:
    return _adaptive_matrix(runs, method, "k")


def _aggregate_heatmap_size(runs: list[AggregateRun]) -> tuple[float, float]:
    return (max(12.4, 0.48 * len(runs) + 6.6), max(4.8, 0.28 * len(runs) + 2.0))


def _style_adaptive_heatmap_axis(ax: Any, runs: list[AggregateRun], *, show_y: bool) -> None:
    ax.set_xticks(range(len(DOMAINS)))
    ax.set_xticklabels([DOMAIN_LABELS[d] for d in DOMAINS], rotation=18, ha="right")
    ax.set_yticks(range(len(runs)))
    ax.set_yticklabels([run.label for run in runs] if show_y else [])
    ax.tick_params(length=0)


def _annotate_adaptive_heatmap(
    ax: Any,
    values: np.ndarray,
    k_values: np.ndarray,
    *,
    image: Any,
    value_fmt: str,
) -> None:
    fontsize = 6.8 if values.shape[0] > 12 else 8
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = values[i, j]
            if not np.isfinite(value):
                ax.text(j, i, "NA", ha="center", va="center", fontsize=fontsize, color="#657786")
                continue
            k = k_values[i, j]
            text = value_fmt.format(value)
            if np.isfinite(k):
                text = f"{text}\nk={int(k)}"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=fontsize,
                color=_contrast_text_color(image, float(value)),
            )


def _add_right_colorbar(fig: Any, image: Any, label: str) -> None:
    cax = fig.add_axes([0.89, 0.24, 0.018, 0.56])
    colorbar = fig.colorbar(image, cax=cax)
    colorbar.set_label(label, labelpad=8)


def _add_bottom_colorbar(fig: Any, image: Any, label: str) -> None:
    cax = fig.add_axes([0.22, 0.075, 0.56, 0.024])
    colorbar = fig.colorbar(image, cax=cax, orientation="horizontal")
    colorbar.set_label(label, labelpad=4)


def _two_slope_norm(vmin: float, vmax: float) -> Any:
    from matplotlib.colors import TwoSlopeNorm

    return TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)


def _colormap_with_bad(plt: Any, name: str, bad: str) -> Any:
    cmap = plt.get_cmap(name).copy()
    cmap.set_bad(bad)
    return cmap


def _contrast_text_color(image: Any, value: float) -> str:
    rgba = image.cmap(image.norm(value))
    luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
    return "white" if luminance < 0.48 else "#17202A"


def _symmetric_limit(matrices: list[np.ndarray]) -> float:
    finite = [np.abs(matrix[np.isfinite(matrix)]) for matrix in matrices]
    finite = [values for values in finite if values.size]
    if not finite:
        return 1.0
    value = float(np.max(np.concatenate(finite)))
    return max(value, 1e-6)


def _scatter_limit(xs: list[float], ys: list[float]) -> float:
    values = np.asarray(xs + ys, dtype=float)
    values = np.abs(values[np.isfinite(values)])
    if values.size == 0:
        return 1.0
    return max(float(values.max()) * 1.08, 1e-6)


def _method_label(method: str) -> str:
    return "t-test" if method == "t_test" else "DiM"


def _annotate_bars(ax: Any) -> None:
    for container in ax.containers:
        for bar in container:
            height = bar.get_height()
            if height <= 0:
                continue
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + 0.25,
                f"{int(height)}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
