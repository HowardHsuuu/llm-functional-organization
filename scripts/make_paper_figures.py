from __future__ import annotations

import csv
import json
import math
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np


DOMAINS = ["language", "reasoning", "emotion", "tom"]
DOMAIN_LABELS = {
    "language": "Language",
    "reasoning": "Reasoning",
    "emotion": "Emotion",
    "tom": "ToM",
}
DOMAIN_COLORS = {
    "language": "#0072B2",
    "reasoning": "#E69F00",
    "emotion": "#CC79A7",
    "tom": "#009E73",
}
AXIS_COLOR = "#29313d"
GRID_COLOR = "#e8eaed"
MUTED = "#667085"
POSITIVE = "#40916c"
WEAK = "#d0d5dd"
NEGATIVE = "#b42318"

RESULTS_ROOT = Path(os.environ.get("PAPER_RESULTS_ROOT", "outputs/results"))
FIGURES_DIR = Path(os.environ.get("PAPER_FIGURES_DIR", "paper/figures"))
CLEAN_FIGURES = os.environ.get("PAPER_CLEAN_FIGURES", "1") != "0"
WRITE_SOURCE_TABLES = os.environ.get("PAPER_WRITE_SOURCE_TABLES", "0") == "1"
SAVE_PNG = os.environ.get("PAPER_SAVE_PNG", "0") == "1"
GENERATED_FIGURE_NAMES = {
    "fig2_behavior_causal_validation.pdf",
    "fig2_behavior_causal_validation.png",
    "fig3_four_domain_organization_profile.pdf",
    "fig3_four_domain_organization_profile.png",
    "fig4_domain_relation_analysis.pdf",
    "fig4_domain_relation_analysis.png",
    "paper_figure_manifest.json",
    "source_cross_model_specificity.csv",
    "source_domain_profile.csv",
    "source_fig2_display_specificity.csv",
    "source_organization_relations.csv",
    "source_organization_substrates.csv",
    "source_random_init_relations.csv",
    "source_specificity_selected.csv",
}
CASE_MODEL = os.environ.get("PAPER_CASE_MODEL", "Qwen2.5-3B-Instruct")
CASE_TAG = f"{CASE_MODEL}_n500_prontoqa_bigtom"
CASE_DIR = RESULTS_ROOT / CASE_TAG
RANDOM_CASE_DIR = RESULTS_ROOT / f"{CASE_TAG}_random"
METHOD = os.environ.get("PAPER_LOCALIZER_METHOD", "layer_unit_abs_t")
SELECTED_K = {
    "language": int(os.environ.get("PAPER_K_LANGUAGE", "200")),
    "reasoning": int(os.environ.get("PAPER_K_REASONING", "200")),
    "emotion": int(os.environ.get("PAPER_K_EMOTION", "100")),
    "tom": int(os.environ.get("PAPER_K_TOM", "500")),
}
FIG2_DISPLAY_K = SELECTED_K
MIN_TARGET_DROP = float(os.environ.get("PAPER_MIN_TARGET_DROP", "0.1"))
MIN_ACCURACY_DROP = float(os.environ.get("PAPER_MIN_ACCURACY_DROP", "0.05"))
DEPRECATED_SOURCE_FIELDS = {
    "validated_effect",
    "random_p_value",
    "random_drop_mean",
    "random_n",
    "random_control",
    "random_target_drop_mean",
}


def main() -> None:
    source = load_source_data()
    tables = build_summary_tables(source)

    prepare_output_dir(FIGURES_DIR)
    if WRITE_SOURCE_TABLES:
        write_source_tables(tables, FIGURES_DIR)
        write_manifest(source, tables, FIGURES_DIR)

    plot_fig2_behavior_causal(source, tables, FIGURES_DIR)
    plot_fig3_organization_profile(source, tables, FIGURES_DIR)
    plot_fig4_domain_relations(source, FIGURES_DIR)

    if WRITE_SOURCE_TABLES:
        print(f"Wrote figures and source tables to {FIGURES_DIR}")
    else:
        print(f"Wrote figures to {FIGURES_DIR}")
    print("Generated: fig2_behavior_causal_validation, fig3_four_domain_organization_profile, fig4_domain_relation_analysis")


def prepare_output_dir(path: Path) -> None:
    if CLEAN_FIGURES and path.exists():
        for child in path.iterdir():
            if child.name in GENERATED_FIGURE_NAMES:
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
    path.mkdir(parents=True, exist_ok=True)


def load_source_data() -> dict[str, Any]:
    specificity_path = CASE_DIR / "benchmark_specificity_abs_t" / "benchmark_specificity_summary.csv"
    organization_dir = CASE_DIR / "organization_abs_t_selected"
    random_organization_dir = RANDOM_CASE_DIR / "organization_abs_t_selected"
    required = [
        specificity_path,
        organization_dir / "organization_analysis.json",
        organization_dir / "organization_substrates.csv",
        organization_dir / "organization_relations.csv",
        random_organization_dir / "organization_analysis.json",
        random_organization_dir / "organization_relations.csv",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise SystemExit("Missing required paper figure inputs:\n" + "\n".join(missing))

    return {
        "case_model": CASE_MODEL,
        "case_dir": CASE_DIR,
        "specificity": read_csv(specificity_path),
        "organization": json.loads((organization_dir / "organization_analysis.json").read_text(encoding="utf-8")),
        "substrates": read_csv(organization_dir / "organization_substrates.csv"),
        "relations": read_csv(organization_dir / "organization_relations.csv"),
        "random_organization": json.loads((random_organization_dir / "organization_analysis.json").read_text(encoding="utf-8")),
        "random_relations": read_csv(random_organization_dir / "organization_relations.csv"),
        "specificity_rows": load_all_specificity_rows(RESULTS_ROOT),
    }


def load_all_specificity_rows(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(root.glob("*/benchmark_specificity_abs_t/benchmark_specificity_summary.csv")):
        model = model_from_result_path(path)
        for row in read_csv(path):
            row["model"] = model
            rows.append(row)
    return rows


def model_from_result_path(path: Path) -> str:
    for parent in path.parents:
        if parent.name.endswith("_n500_prontoqa_bigtom"):
            return parent.name.replace("_n500_prontoqa_bigtom", "")
    return path.parts[-3].replace("_n500_prontoqa_bigtom", "")


def build_summary_tables(source: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    specificity_selected = selected_specificity_rows(source["specificity"], method=METHOD, selected_k=SELECTED_K)
    fig2_display_specificity = selected_specificity_rows(source["specificity"], method=METHOD, selected_k=FIG2_DISPLAY_K)
    cross_model_specificity = cross_model_specificity_summary(source["specificity_rows"])
    organization_substrates = organization_substrate_rows_from_json(source["organization"])
    validate_organization_k(organization_substrates, SELECTED_K)
    organization_relations = normalize_rows(source["relations"])
    random_init_relations = normalize_rows(source["random_relations"])

    domain_profile: list[dict[str, Any]] = []
    specificity_by_domain = {row["domain"]: row for row in specificity_selected}
    for domain in DOMAINS:
        spec = specificity_by_domain[domain]
        domain_profile.append(
            {
                "model": CASE_MODEL,
                "domain": domain,
                "selected_k": SELECTED_K[domain],
                "self_ablation_active": spec["active"],
                "max_specific": spec["max_specific"],
                "mean_specific": spec["mean_specific"],
                "specificity_ic": spec["specificity_ic"],
                "specificity_margin_to_max": spec["specificity_margin_to_max"],
                "target_drop": spec["target_drop"],
                "off_target_mean_drop": spec["off_target_mean_drop"],
                "off_target_max_drop": spec["off_target_max_drop"],
            }
        )

    return {
        "specificity_selected": specificity_selected,
        "fig2_display_specificity": fig2_display_specificity,
        "cross_model_specificity": cross_model_specificity,
        "organization_substrates": organization_substrates,
        "organization_relations": organization_relations,
        "random_init_relations": random_init_relations,
        "domain_profile": domain_profile,
    }


def organization_substrate_rows_from_json(organization: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for domain in DOMAINS:
        row = dict(organization.get("substrates", {}).get(domain, {}))
        if not row:
            raise SystemExit(f"Missing organization substrate for {domain}")
        layer_counts = row.get("layer_counts", {})
        row["domain"] = domain
        row["layer_counts_json"] = json.dumps(layer_counts, sort_keys=True)
        rows.append(row)
    return rows


def validate_organization_k(rows: list[dict[str, Any]], selected_k: dict[str, int]) -> None:
    stale = []
    for row in rows:
        domain = row["domain"]
        if domain in selected_k and int(float(row["k"])) != int(selected_k[domain]):
            stale.append(f"{domain}: organization k={row['k']} but selected k={selected_k[domain]}")
    if stale:
        raise SystemExit(
            "Organization outputs do not match the selected-k map used for paper figures.\n"
            + "\n".join(stale)
            + "\nRerun brainlike-eval organization with --selected-k "
            + ",".join(f"{domain}={selected_k[domain]}" for domain in DOMAINS)
        )


def selected_specificity_rows(rows: list[dict[str, Any]], *, method: str, selected_k: dict[str, int]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for domain in DOMAINS:
        matches = [
            row
            for row in rows
            if row["method"] == method
            and row["ablate_domain"] == domain
            and row["eval_domain"] == domain
            and int(row["k"]) == int(selected_k[domain])
        ]
        if not matches:
            raise SystemExit(f"Missing selected specificity row for {domain}/{method}/k={selected_k[domain]}")
        row = dict(matches[0])
        row["model"] = CASE_MODEL
        row["domain"] = domain
        row["active"] = to_bool(row["active"])
        row["mean_specific"] = to_bool(row["mean_specific"])
        row["max_specific"] = to_bool(row["max_specific"])
        numeric_fields(row)
        out.append(row)
    return out


def cross_model_specificity_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for raw in rows:
        if raw.get("method") != METHOD or raw.get("ablate_domain") != raw.get("eval_domain"):
            continue
        row = dict(raw)
        row["active"] = to_bool(row["active"])
        row["mean_specific"] = to_bool(row["mean_specific"])
        row["max_specific"] = to_bool(row["max_specific"])
        numeric_fields(row)
        grouped.setdefault((row["model"], row["ablate_domain"]), []).append(row)
    out = []
    for (model, domain), group in sorted(grouped.items(), key=lambda item: (model_sort_key(item[0][0]), DOMAINS.index(item[0][1]))):
        group = [row for row in group if is_nontrivial_target_effect(row)]
        if not group:
            continue
        best = max(
            group,
            key=specificity_selection_key,
        )
        best = dict(best)
        best["domain"] = domain
        out.append(best)
    return out


def specificity_selection_key(row: dict[str, Any]) -> tuple[bool, bool, bool, bool, float, float, float, int]:
    target = float(row.get("target_drop") or 0.0)
    active = bool(row.get("active")) or target > 0
    return (
        is_nontrivial_target_effect(row),
        active,
        bool(row.get("max_specific")),
        bool(row.get("mean_specific")),
        float(row.get("specificity_ic") or 0.0),
        target,
        selected_accuracy_drop(row),
        -int(row.get("k") or 0),
    )


def is_nontrivial_target_effect(row: dict[str, Any]) -> bool:
    target = float(row.get("target_drop") or 0.0)
    active = bool(row.get("active")) or target > 0
    return active and (target >= MIN_TARGET_DROP or selected_accuracy_drop(row) >= MIN_ACCURACY_DROP)


def selected_accuracy_drop(row: dict[str, Any]) -> float:
    return float(row.get("baseline_accuracy") or 0.0) - float(row.get("ablated_accuracy") or 0.0)


def write_source_tables(tables: dict[str, list[dict[str, Any]]], out_dir: Path) -> None:
    for name, rows in tables.items():
        write_csv_rows(out_dir / f"source_{name}.csv", rows)


def write_manifest(source: dict[str, Any], tables: dict[str, list[dict[str, Any]]], out_dir: Path) -> None:
    manifest = {
        "case_model": CASE_MODEL,
        "method": METHOD,
        "selected_k": SELECTED_K,
        "fig2_display_k": FIG2_DISPLAY_K,
        "result_root": str(RESULTS_ROOT),
        "case_dir": str(CASE_DIR),
        "figures": {
            "fig2_behavior_causal_validation": "Ablation target effects and off-target specificity profile.",
            "fig3_four_domain_organization_profile": "Selected layer-unit depth profile.",
            "fig4_domain_relation_analysis": "Trained vs. random-init CKA baseline and selected layer-unit overlap.",
        },
        "source_rows": {name: len(rows) for name, rows in tables.items()},
    }
    (out_dir / "paper_figure_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def plot_fig2_behavior_causal(source: dict[str, Any], tables: dict[str, list[dict[str, Any]]], out_dir: Path) -> None:
    plt = configured_plt()
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.75), gridspec_kw={"width_ratios": [1.05, 1.0]})
    fig.subplots_adjust(wspace=0.34)

    spec_matrix = specificity_drop_matrix(source["specificity"], method=METHOD, selected_k=SELECTED_K)
    ax = axes[0]
    vmax = max(0.1, float(np.nanmax(np.abs(spec_matrix))))
    im = ax.imshow(spec_matrix, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(DOMAINS)), [DOMAIN_LABELS[d] for d in DOMAINS], rotation=25, ha="right")
    ax.set_yticks(range(len(DOMAINS)), [DOMAIN_LABELS[d] for d in DOMAINS])
    ax.set_xlabel("Evaluated benchmark")
    ax.set_ylabel("Ablated substrate")
    ax.set_title("Ablation specificity")
    for i in range(len(DOMAINS)):
        for j in range(len(DOMAINS)):
            value = spec_matrix[i, j]
            color = "white" if abs(value) > 0.55 * vmax else AXIS_COLOR
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=6.4, color=color)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.ax.tick_params(labelsize=6.5)
    panel_label(ax, "A")

    ax = axes[1]
    display_rows = {row["domain"]: row for row in tables["fig2_display_specificity"]}
    x = np.arange(len(DOMAINS))
    width = 0.24
    target = [float(display_rows[domain]["target_drop"]) for domain in DOMAINS]
    off_mean = [float(display_rows[domain]["off_target_mean_drop"]) for domain in DOMAINS]
    off_max = [float(display_rows[domain]["off_target_max_drop"]) for domain in DOMAINS]
    ax.bar(x - width, target, width=width, color="#2f855a", label="Target")
    ax.bar(x, off_mean, width=width, color="#9ecae1", label="Off-target mean")
    ax.bar(x + width, off_max, width=width, color="#d0d5dd", label="Off-target max")
    ax.axhline(0, color="#98a2b3", linewidth=0.8)
    ax.set_xticks(x, [f"{DOMAIN_LABELS[d]}\nk={FIG2_DISPLAY_K[d]}" for d in DOMAINS])
    ax.set_ylabel("Benchmark margin drop")
    ax.set_title("Target and off-target effects")
    finish_axis(ax)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.02), ncol=1)
    panel_label(ax, "B")

    save_figure(fig, out_dir, "fig2_behavior_causal_validation")


def plot_fig3_organization_profile(source: dict[str, Any], tables: dict[str, list[dict[str, Any]]], out_dir: Path) -> None:
    plt = configured_plt()
    fig, ax_layers = plt.subplots(figsize=(7.4, 2.7))

    substrates = {row["domain"]: row for row in tables["organization_substrates"]}
    ylabels = [
        f"{DOMAIN_LABELS[d]}   k={int(float(substrates[d]['k']))}, peak L{int(float(substrates[d]['peak_layer']))}"
        for d in DOMAINS
    ]

    layer_matrix, layers = layer_profile_matrix(tables["organization_substrates"])
    im = ax_layers.imshow(layer_matrix, aspect="auto", cmap="mako" if has_mako() else "viridis")
    ax_layers.set_yticks(range(len(DOMAINS)), ylabels)
    tick_layers = list(range(0, max(layers) + 1, 5))
    ax_layers.set_xticks([layers.index(layer) for layer in tick_layers if layer in layers], [str(layer) for layer in tick_layers if layer in layers])
    ax_layers.set_xlabel("Layer")
    ax_layers.set_title("Selected layer-unit depth profiles")
    for spine in ax_layers.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax_layers, fraction=0.025, pad=0.015)
    cbar.ax.set_ylabel("Within-domain fraction", rotation=270, labelpad=10)

    save_figure(fig, out_dir, "fig3_four_domain_organization_profile")


def plot_fig4_domain_relations(source: dict[str, Any], out_dir: Path) -> None:
    plt = configured_plt()
    fig = plt.figure(figsize=(7.4, 2.75))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.0], wspace=0.43)
    ax_cka = fig.add_subplot(grid[0, 0])
    ax_random = fig.add_subplot(grid[0, 1])
    ax_iou = fig.add_subplot(grid[0, 2])

    relations = normalize_rows(source["relations"])
    random_relations = normalize_rows(source["random_relations"])
    cka = relation_matrix(relations, "full_last_layer_cka")
    random_cka = relation_matrix(random_relations, "full_last_layer_cka")
    iou = relation_matrix(relations, "layer_unit_iou")
    cka_vmax = max(float(np.nanmax(cka)), float(np.nanmax(random_cka)))

    plot_symmetric_heatmap(ax_cka, cka, title="Trained CKA", cmap="Blues", value_format=".3f", vmax=cka_vmax)
    panel_label(ax_cka, "A")
    plot_symmetric_heatmap(ax_random, random_cka, title="Random-init CKA", cmap="Blues", value_format=".3f", vmax=cka_vmax)
    panel_label(ax_random, "B")
    plot_symmetric_heatmap(ax_iou, iou, title="Layer-unit overlap", cmap="Greens", value_format=".3f")
    panel_label(ax_iou, "C")

    save_figure(fig, out_dir, "fig4_domain_relation_analysis")


def specificity_drop_matrix(rows: list[dict[str, Any]], *, method: str, selected_k: dict[str, int]) -> np.ndarray:
    matrix = np.full((len(DOMAINS), len(DOMAINS)), np.nan, dtype=float)
    for row in rows:
        if row.get("method") != method:
            continue
        ablate = row.get("ablate_domain")
        eval_domain = row.get("eval_domain")
        if ablate not in DOMAINS or eval_domain not in DOMAINS:
            continue
        if int(row["k"]) != int(selected_k[ablate]):
            continue
        matrix[DOMAINS.index(ablate), DOMAINS.index(eval_domain)] = float(row["drop"])
    if np.isnan(matrix).any():
        raise SystemExit("Specificity matrix has missing values for selected k.")
    return matrix


def layer_profile_matrix(substrate_rows: list[dict[str, Any]]) -> tuple[np.ndarray, list[int]]:
    counts_by_domain: dict[str, dict[int, float]] = {}
    max_layer = 0
    for row in substrate_rows:
        domain = row["domain"]
        counts = json.loads(row["layer_counts_json"]) if isinstance(row["layer_counts_json"], str) else {}
        parsed = {int(layer): float(count) for layer, count in counts.items()}
        counts_by_domain[domain] = parsed
        if parsed:
            max_layer = max(max_layer, max(parsed))
    layers = list(range(max_layer + 1))
    matrix = np.zeros((len(DOMAINS), len(layers)), dtype=float)
    for i, domain in enumerate(DOMAINS):
        counts = counts_by_domain.get(domain, {})
        total = sum(counts.values()) or 1.0
        for j, layer in enumerate(layers):
            matrix[i, j] = counts.get(layer, 0.0) / total
    return matrix, layers


def relation_matrix(relations: list[dict[str, Any]], field: str) -> np.ndarray:
    matrix = np.zeros((len(DOMAINS), len(DOMAINS)), dtype=float)
    for i in range(len(DOMAINS)):
        matrix[i, i] = np.nan
    for row in relations:
        a = row["domain_a"]
        b = row["domain_b"]
        value = float(row[field])
        i = DOMAINS.index(a)
        j = DOMAINS.index(b)
        matrix[i, j] = value
        matrix[j, i] = value
    return matrix


def plot_symmetric_heatmap(ax, matrix: np.ndarray, *, title: str, cmap: str, value_format: str, vmax: float | None = None) -> None:
    plot_matrix = np.ma.masked_invalid(matrix)
    if vmax is None:
        vmax = float(np.nanmax(matrix)) if np.isfinite(matrix).any() else 1.0
    im = ax.imshow(plot_matrix, cmap=cmap, vmin=0, vmax=max(float(vmax), 1e-6), aspect="equal")
    ax.set_xticks(range(len(DOMAINS)), [DOMAIN_LABELS[d] for d in DOMAINS], rotation=30, ha="right")
    ax.set_yticks(range(len(DOMAINS)), [DOMAIN_LABELS[d] for d in DOMAINS])
    ax.tick_params(axis="both", length=0)
    ax.set_title(title)
    for i in range(len(DOMAINS)):
        for j in range(len(DOMAINS)):
            if i == j:
                ax.text(j, i, "", ha="center", va="center")
            else:
                ax.text(j, i, format(float(matrix[i, j]), value_format), ha="center", va="center", fontsize=6.4, color=AXIS_COLOR)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.02)


def configured_plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from cycler import cycler

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.4,
            "axes.titlesize": 8.2,
            "axes.labelsize": 7.4,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.6,
            "figure.dpi": 180,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.edgecolor": AXIS_COLOR,
            "axes.linewidth": 0.65,
            "axes.labelcolor": AXIS_COLOR,
            "xtick.color": AXIS_COLOR,
            "ytick.color": AXIS_COLOR,
            "text.color": AXIS_COLOR,
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.prop_cycle": cycler(color=list(DOMAIN_COLORS.values())),
        }
    )
    return plt


def listed_cmap(colors: list[str]):
    from matplotlib.colors import ListedColormap

    return ListedColormap(colors)


def has_mako() -> bool:
    # Matplotlib does not ship seaborn's mako colormap by default.
    return False


def panel_label(ax, label: str) -> None:
    ax.text(
        -0.10,
        1.05,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.0,
        fontweight="bold",
        color=AXIS_COLOR,
    )


def finish_axis(ax) -> None:
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.55)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_figure(fig, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.035)
    if SAVE_PNG:
        fig.savefig(out_dir / f"{stem}.png", bbox_inches="tight", pad_inches=0.035)
    configured_plt().close(fig)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if rows:
        fields = [
            key
            for key in dict.fromkeys(key for row in rows for key in row.keys())
            if key not in DEPRECATED_SOURCE_FIELDS
        ]
    else:
        fields = []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{field: serialize_value(row.get(field, "")) for field in fields} for row in rows])


def normalize_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{key: parse_scalar(value) for key, value in row.items()} for row in rows]


def numeric_fields(row: dict[str, Any]) -> None:
    for key, value in list(row.items()):
        row[key] = parse_scalar(value)


def parse_scalar(value: Any) -> Any:
    if value in (None, ""):
        return ""
    if isinstance(value, bool | int | float):
        return value
    text = str(value)
    if text in {"True", "False"}:
        return text == "True"
    try:
        number = float(text)
    except ValueError:
        return value
    if math.isfinite(number) and number.is_integer():
        return int(number)
    return number


def to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "yes", "1"}


def serialize_value(value: Any) -> Any:
    if isinstance(value, bool):
        return "yes" if value else "no"
    return value


def model_sort_key(model: str) -> tuple[int, float, int, str]:
    family_rank = 0 if model.startswith("Qwen") else 1 if model.startswith("Llama") else 2
    size = 0.0
    import re

    match = re.search(r"(\d+(?:\.\d+)?)B", model)
    if match:
        size = float(match.group(1))
    instruct = 1 if ("Instruct" in model or model.endswith("-it")) else 0
    return family_rank, size, instruct, model


if __name__ == "__main__":
    main()
