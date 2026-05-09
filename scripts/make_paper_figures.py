from __future__ import annotations

import csv
import json
import math
import os
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from brainlike_eval.plotting.paper import collect_aggregate_runs
from summarize_benchmark_gate import DEFAULT_MIN_ACCURACY, summarize_gate


DOMAINS = ["language", "reasoning", "emotion", "tom"]
DOMAIN_LABELS = {
    "language": "Language",
    "reasoning": "Reasoning",
    "emotion": "Emotion",
    "tom": "ToM",
}
COMPONENTS = ["attention_head", "attention_output", "mlp_gate", "mlp_intermediate", "residual"]
COMPONENT_LABELS = {
    "attention_head": "Attn heads",
    "attention_output": "Attn output",
    "mlp_gate": "MLP gate",
    "mlp_intermediate": "MLP interm.",
    "residual": "Residual",
}
FAMILY_COLORS = {
    "Qwen2.5": "#2f6f8f",
    "Llama-3.2": "#b96d2d",
    "Llama": "#8f4f63",
}
METHOD_COLORS = {
    "t_test": "#4c6f9f",
    "dim": "#6aa89e",
}
AXIS_COLOR = "#2a2f36"
GRID_COLOR = "#d9dde2"
SEQUENTIAL_CMAP = "cividis"
OVERLAP_CMAP = "Blues"
CKA_STAT_METRICS = [
    ("cka_mean", "Mean pairwise CKA"),
    ("cka_language_tom", "Language-ToM CKA"),
]
BENCHMARK_SUBDIR = os.environ.get("PAPER_BENCHMARK_SUBDIR", "benchmark_validation_final")
BENCHMARK_MIN_RANDOM = int(os.environ.get("PAPER_BENCHMARK_MIN_RANDOM", "20"))
BENCHMARK_ALPHA = float(os.environ.get("PAPER_BENCHMARK_ALPHA", "0.05"))
BENCHMARK_SUPPORT_ALPHA = float(os.environ.get("PAPER_BENCHMARK_SUPPORT_ALPHA", "0.10"))
BENCHMARK_MIN_EFFECT = float(os.environ.get("PAPER_BENCHMARK_MIN_EFFECT", "0.0"))
GATE_STATUS_LABELS = {
    0: "No final data",
    1: "Weak/no clear evidence",
    2: "Behavior only",
    3: "Causally active substrate",
    4: "Behavior-validated network",
}
GATE_STATUS_COLORS = {
    0: "#eef0f3",
    1: "#f4cfad",
    2: "#9cc7dc",
    3: "#cab6d9",
    4: "#3f8f73",
}


def main() -> None:
    root = Path("outputs/results")
    figures_dir = Path("paper/figures")
    figures_dir.mkdir(parents=True, exist_ok=True)

    all_runs = collect_aggregate_runs(root, pattern="*_n500_prontoqa_bigtom")
    runs, excluded = select_paper_runs(all_runs)
    write_run_manifest(runs, excluded, figures_dir)
    if os.environ.get("STRICT_PAPER_FIGURES") == "1" and excluded:
        skipped = ", ".join(f"{row['model']}:{row['reason']}" for row in excluded)
        raise SystemExit(f"STRICT_PAPER_FIGURES=1 refused to skip runs: {skipped}")
    runs = sorted(runs, key=_run_sort_key)
    if not runs:
        raise SystemExit("No complete runs found.")

    write_metrics_csv(runs, figures_dir / "paper_model_metrics.csv")
    write_family_stats_csv(runs, figures_dir / "paper_family_stats.csv")
    write_family_layerwise_cka_csv(runs, figures_dir / "paper_family_layerwise_cka.csv")
    gate_rows = write_benchmark_gate_csv(
        root,
        figures_dir / "paper_benchmark_gate.tsv",
        subdir=BENCHMARK_SUBDIR,
    )
    domain_rows = write_domain_profile_csv(gate_rows, figures_dir / "paper_domain_profile.csv")
    representative = choose_representative_case(gate_rows)
    plot_framework(figures_dir)
    plot_domain_gate_profile(domain_rows, figures_dir)
    plot_domain_evidence_panels(gate_rows, figures_dir)
    plot_domain_claim_map(domain_rows, figures_dir)
    plot_component_example(
        representative.get("results_dir", Path("outputs/results/Qwen2.5-3B_n500_prontoqa_bigtom")),
        figures_dir,
        stem="fig5_component_profile_case_study",
    )
    plot_cross_model_profile(runs, figures_dir, stem="fig6_geometry_profile")
    print(f"Included {len(runs)} runs; excluded {len(excluded)} runs. See {figures_dir / 'paper_figure_manifest.json'}")
    print(f"Benchmark gate rows: {len(gate_rows)} from subdir {BENCHMARK_SUBDIR}")
    print(f"Wrote paper figures to {figures_dir}")


def select_paper_runs(runs) -> tuple[list[object], list[dict[str, object]]]:
    included = []
    excluded = []
    for run in runs:
        reasons = []
        if run.family == "Gemma":
            reasons.append("excluded_family_gemma_currently_incomplete")
        if run.cka_mean is None:
            reasons.append("missing_cka_mean")
        if run.rsa_rho is None:
            reasons.append("missing_rsa_target")
        if reasons:
            excluded.append(
                {
                    "model": run.name,
                    "results_dir": str(run.results_dir),
                    "family": run.family,
                    "reason": ",".join(reasons),
                }
            )
        else:
            included.append(run)
    return included, excluded


def write_run_manifest(runs, excluded: list[dict[str, object]], figures_dir: Path) -> None:
    manifest = {
        "included": [
            {
                "model": run.name,
                "results_dir": str(run.results_dir),
                "family": run.family,
                "size_b": run.size_b,
                "instruct": run.instruct,
            }
            for run in sorted(runs, key=_run_sort_key)
        ],
        "excluded": excluded,
    }
    (figures_dir / "paper_figure_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    with (figures_dir / "paper_figure_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["status", "model", "family", "size_b", "instruct", "results_dir", "reason"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in manifest["included"]:
            writer.writerow({"status": "included", **row, "reason": ""})
        for row in excluded:
            writer.writerow({"status": "excluded", **row, "size_b": "", "instruct": ""})


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 8,
            "figure.dpi": 160,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.edgecolor": AXIS_COLOR,
            "axes.linewidth": 0.8,
            "axes.titleweight": "bold",
            "xtick.color": AXIS_COLOR,
            "ytick.color": AXIS_COLOR,
            "text.color": AXIS_COLOR,
        }
    )
    return plt


def _save(fig, figures_dir: Path, stem: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(figures_dir / f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.03)
    _plt().close(fig)


def _panel_label(ax, label: str) -> None:
    ax.text(
        -0.13,
        1.08,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10,
        fontweight="bold",
        color=AXIS_COLOR,
    )


def _finish_axis(ax) -> None:
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.7, alpha=0.75)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _run_sort_key(run) -> tuple[int, float, int, str]:
    family_order = {"Qwen2.5": 0, "Llama-3.2": 1, "Llama": 2}
    return (family_order.get(run.family, 99), run.size_b, int(run.instruct), run.name)


def _short_label(run) -> str:
    family = {
        "Qwen2.5": "Qwen",
        "Llama-3.2": "L3.2",
        "Llama": "L3.1",
    }.get(run.family, run.family)
    suffix = "-I" if run.instruct else ""
    return f"{family} {run.size_b:g}B{suffix}"


def _marker(run) -> str:
    return "^" if run.instruct else "o"


def _family_color(run) -> str:
    return FAMILY_COLORS.get(run.family, "#666666")


def _family_label(family: str) -> str:
    return {
        "Qwen2.5": "Qwen2.5",
        "Llama-3.2": "Llama-3.2",
        "Llama": "Llama-3.1",
        "Llama combined": "Llama combined",
    }.get(family, family)


def _metric_value(run, metric: str) -> float | None:
    if metric == "cka_mean":
        return run.cka_mean
    if metric == "cka_language_tom":
        return run.cka.get("language_vs_tom")
    value = getattr(run, metric, None)
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def _adaptive_value(run, method: str, domain: str, field: str) -> float | None:
    value = run.adaptive.get(method, {}).get(domain, {}).get(field)
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def _mean_iou(run, key: str) -> float | None:
    values = [float(v) for v in run.validated_iou.get(key, {}).values() if isinstance(v, (int, float))]
    return float(np.mean(values)) if values else None


def _target_values(runs, method: str) -> list[float]:
    values = []
    for run in runs:
        for domain in DOMAINS:
            value = _adaptive_value(run, method, domain, "target_effect")
            if value is not None:
                values.append(value)
    return values


def _ic_values(runs, method: str) -> list[float]:
    values = []
    for run in runs:
        for domain in DOMAINS:
            value = _adaptive_value(run, method, domain, "ic")
            if value is not None:
                values.append(value)
    return values


def write_metrics_csv(runs, path: Path) -> None:
    fields = [
        "model",
        "family",
        "size_b",
        "instruct",
        "cka_mean",
        "cka_language_tom",
        "cka_language_reasoning",
        "cka_reasoning_tom",
        "rsa_target",
        "rsa_between_within",
        "t_test_iou",
        "dim_iou",
        "same_domain_iou",
        "t_test_target_mean",
        "dim_target_mean",
        "t_test_ic_mean",
        "dim_ic_mean",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            writer.writerow(
                {
                    "model": run.name,
                    "family": run.family,
                    "size_b": run.size_b,
                    "instruct": run.instruct,
                    "cka_mean": run.cka_mean,
                    "cka_language_tom": run.cka.get("language_vs_tom"),
                    "cka_language_reasoning": run.cka.get("language_vs_reasoning"),
                    "cka_reasoning_tom": run.cka.get("reasoning_vs_tom"),
                    "rsa_target": run.rsa_rho,
                    "rsa_between_within": run.rsa_between_within,
                    "t_test_iou": _mean_iou(run, "t_test_pairwise"),
                    "dim_iou": _mean_iou(run, "dim_pairwise"),
                    "same_domain_iou": _mean_iou(run, "cross_method"),
                    "t_test_target_mean": np.mean(
                        [
                            _adaptive_value(run, "t_test", domain, "target_effect")
                            for domain in DOMAINS
                            if _adaptive_value(run, "t_test", domain, "target_effect") is not None
                        ]
                    ),
                    "dim_target_mean": np.mean(
                        [
                            _adaptive_value(run, "dim", domain, "target_effect")
                            for domain in DOMAINS
                            if _adaptive_value(run, "dim", domain, "target_effect") is not None
                        ]
                    ),
                    "t_test_ic_mean": np.mean(
                        [
                            _adaptive_value(run, "t_test", domain, "ic")
                            for domain in DOMAINS
                            if _adaptive_value(run, "t_test", domain, "ic") is not None
                        ]
                    ),
                    "dim_ic_mean": np.mean(
                        [
                            _adaptive_value(run, "dim", domain, "ic")
                            for domain in DOMAINS
                            if _adaptive_value(run, "dim", domain, "ic") is not None
                        ]
                    ),
                }
            )


def write_family_stats_csv(runs, path: Path) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(20260507)
    rows: list[dict[str, object]] = []
    stats: dict[str, dict[str, float]] = {}
    families = ["Qwen2.5", "Llama-3.2", "Llama"]

    for metric, label in CKA_STAT_METRICS:
        for family in families:
            values = [_metric_value(run, metric) for run in runs if run.family == family]
            values = [float(v) for v in values if v is not None]
            if not values:
                continue
            mean, lo, hi = _bootstrap_mean_ci(values, rng)
            rows.append(
                {
                    "kind": "family_ci",
                    "metric": metric,
                    "label": label,
                    "family": _family_label(family),
                    "n": len(values),
                    "mean": mean,
                    "ci_low": lo,
                    "ci_high": hi,
                    "diff_qwen_minus_llama": "",
                    "p_qwen_lower": "",
                    "p_two_sided": "",
                }
            )
            stats[f"{metric}:{family}:mean"] = {"mean": mean, "ci_low": lo, "ci_high": hi, "n": len(values)}

        llama_values = [
            _metric_value(run, metric)
            for run in runs
            if run.family in {"Llama-3.2", "Llama"}
        ]
        llama_values = [float(v) for v in llama_values if v is not None]
        if llama_values:
            mean, lo, hi = _bootstrap_mean_ci(llama_values, rng)
            rows.append(
                {
                    "kind": "family_ci",
                    "metric": metric,
                    "label": label,
                    "family": "Llama combined",
                    "n": len(llama_values),
                    "mean": mean,
                    "ci_low": lo,
                    "ci_high": hi,
                    "diff_qwen_minus_llama": "",
                    "p_qwen_lower": "",
                    "p_two_sided": "",
                }
            )
            stats[f"{metric}:Llama combined:mean"] = {"mean": mean, "ci_low": lo, "ci_high": hi, "n": len(llama_values)}

        perm = _qwen_vs_llama_exact_permutation(runs, metric)
        if perm:
            rows.append(
                {
                    "kind": "qwen_vs_llama_permutation",
                    "metric": metric,
                    "label": label,
                    "family": "Qwen2.5 vs Llama combined",
                    "n": f"{perm['qwen_n']} vs {perm['llama_n']}",
                    "mean": "",
                    "ci_low": "",
                    "ci_high": "",
                    "diff_qwen_minus_llama": perm["diff"],
                    "p_qwen_lower": perm["p_qwen_lower"],
                    "p_two_sided": perm["p_two_sided"],
                }
            )
            stats[f"{metric}:qwen_vs_llama"] = perm

    fields = [
        "kind",
        "metric",
        "label",
        "family",
        "n",
        "mean",
        "ci_low",
        "ci_high",
        "diff_qwen_minus_llama",
        "p_qwen_lower",
        "p_two_sided",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return stats


def write_benchmark_gate_csv(results_root: Path, path: Path, *, subdir: str) -> list[dict[str, object]]:
    rows = summarize_gate(
        results_root,
        subdir=subdir,
        alpha=BENCHMARK_ALPHA,
        support_alpha=BENCHMARK_SUPPORT_ALPHA,
        min_random=BENCHMARK_MIN_RANDOM,
        min_effect=BENCHMARK_MIN_EFFECT,
        min_accuracy=dict(DEFAULT_MIN_ACCURACY),
    )
    rows = [_normalize_gate_row(row) for row in rows]
    fields = [
        "model",
        "domain",
        "method",
        "best_k",
        "baseline_accuracy",
        "baseline_mean_margin",
        "specific_drop",
        "random_drop_mean",
        "validated_effect",
        "random_n",
        "random_p_value",
        "validation_scope",
        "exact_prompt_overlap",
        "raw_text_overlap",
        "semantic_key_overlap",
        "competence_pass",
        "scope_pass",
        "strict_causal_pass",
        "causal_pass",
        "causal_evidence",
        "competence_tier",
        "scope_caveat",
        "behavior_validated",
        "substrate_pass",
        "claim_class",
        "primary_pass",
        "note",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _format_gate_value(row.get(field)) for field in fields})
    return rows


def write_domain_profile_csv(rows: list[dict[str, object]], path: Path) -> list[dict[str, object]]:
    profile_rows: list[dict[str, object]] = []
    by_model_domain: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_model_domain[(str(row["model"]), str(row["domain"]))].append(row)

    for (model, domain), group in sorted(by_model_domain.items(), key=lambda item: (_model_sort_tuple(item[0][0]), DOMAINS.index(item[0][1]))):
        best = _best_gate_row(group)
        status_code = _domain_status_code(group)
        status = GATE_STATUS_LABELS[status_code]
        causal_evidence = _causal_evidence_level(best)
        competence_tier = _competence_tier(best)
        scope_caveat = any(not _as_bool(row.get("scope_pass")) for row in group)
        profile_rows.append(
            {
                "model": model,
                "domain": domain,
                "status": status,
                "status_code": status_code,
                "causal_evidence": causal_evidence,
                "competence_tier": competence_tier,
                "scope_caveat": scope_caveat,
                "best_method": best.get("method", ""),
                "best_k": best.get("best_k", ""),
                "baseline_accuracy": best.get("baseline_accuracy"),
                "validated_effect": best.get("validated_effect"),
                "random_p_value": best.get("random_p_value"),
                "validation_scope": best.get("validation_scope", ""),
                "behavior_validated": status_code == 4,
                "substrate_only": status_code == 3,
                "primary_pass": any(_as_bool(row.get("primary_pass")) for row in group),
                "competence_pass": any(_as_bool(row.get("competence_pass")) for row in group),
                "scope_pass": any(_as_bool(row.get("scope_pass")) for row in group),
                "causal_pass": any(_as_bool(row.get("causal_pass")) for row in group),
            }
        )

    fields = list(profile_rows[0]) if profile_rows else [
        "model",
        "domain",
        "status",
        "status_code",
        "causal_evidence",
        "competence_tier",
        "scope_caveat",
        "best_method",
        "best_k",
        "baseline_accuracy",
        "validated_effect",
        "random_p_value",
        "validation_scope",
        "behavior_validated",
        "substrate_only",
        "primary_pass",
        "competence_pass",
        "scope_pass",
        "causal_pass",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(profile_rows)
    return profile_rows


def choose_representative_case(rows: list[dict[str, object]]) -> dict[str, object]:
    by_model: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_model[str(row["model"])].append(row)
    candidates = []
    for model, group in by_model.items():
        grouped_domains: dict[str, list[dict[str, object]]] = defaultdict(list)
        for row in group:
            grouped_domains[str(row["domain"])].append(row)
        behavior_domains = {
            domain
            for domain, domain_rows in grouped_domains.items()
            if _domain_status_code(domain_rows) == 4
        }
        substrate_domains = {
            domain
            for domain, domain_rows in grouped_domains.items()
            if _domain_status_code(domain_rows) == 3
        }
        tom_effect = _nanmax([
            row.get("validated_effect")
            for row in group
            if str(row.get("domain")) == "tom" and _causal_evidence_level(row) in {"strong", "supportive"}
        ])
        candidates.append(
            (
                len(behavior_domains),
                len(behavior_domains | substrate_domains),
                1 if "tom" in behavior_domains else 0,
                -1.0 if tom_effect is None else float(tom_effect),
                -_model_size(model),
                int(_is_instruct_model(model)),
                model,
            )
        )
    if candidates:
        *_, model = max(candidates)
    else:
        model = "Qwen2.5-3B"
    results_dir = Path("outputs/results") / f"{model}_n500_prontoqa_bigtom"
    if not (results_dir / "component_localization" / "component_localization.json").exists():
        results_dir = Path("outputs/results/Qwen2.5-3B_n500_prontoqa_bigtom")
        model = "Qwen2.5-3B"
    payload = {"model": model, "results_dir": results_dir}
    (Path("paper/figures") / "paper_representative_case.json").write_text(
        json.dumps({"model": model, "results_dir": str(results_dir)}, indent=2),
        encoding="utf-8",
    )
    return payload


def write_language_scorecard_csv(runs, path: Path) -> list[dict[str, object]]:
    raw_rows = []
    for run in runs:
        lang_tom = _metric_value(run, "cka_language_tom")
        lang_reason = run.cka.get("language_vs_reasoning")
        target_t = _adaptive_value(run, "t_test", "language", "target_effect")
        target_dim = _adaptive_value(run, "dim", "language", "target_effect")
        iou_t = _language_control_iou(run, "t_test_pairwise")
        iou_dim = _language_control_iou(run, "dim_pairwise")
        target_best = _nanmax([target_t, target_dim])
        raw_rows.append(
            {
                "model": run.name,
                "family": run.family,
                "size_b": run.size_b,
                "instruct": run.instruct,
                "label": _short_label(run),
                "language_tom_cka": lang_tom,
                "language_reasoning_cka": lang_reason,
                "language_control_cka_mean": _nanmean([lang_tom, lang_reason]),
                "language_ttest_iou_controls": iou_t,
                "language_dim_iou_controls": iou_dim,
                "language_ttest_target_effect": target_t,
                "language_dim_target_effect": target_dim,
                "language_best_target_effect": target_best,
            }
        )

    cka_scores = _minmax_scores([row["language_control_cka_mean"] for row in raw_rows], lower_is_better=True)
    iou_scores = _minmax_scores([row["language_ttest_iou_controls"] for row in raw_rows], lower_is_better=True)
    target_scores = _minmax_scores([row["language_best_target_effect"] for row in raw_rows], lower_is_better=False)
    rows = []
    for row, cka_score, iou_score, target_score in zip(raw_rows, cka_scores, iou_scores, target_scores):
        components = [cka_score, iou_score, target_score]
        score = _nanmean(components)
        row = dict(row)
        row.update(
            {
                "score_repr_separation": cka_score,
                "score_sparse_overlap": iou_score,
                "score_target_relevance": target_score,
                "language_scorecard": score,
            }
        )
        rows.append(row)
    fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def write_family_layerwise_cka_csv(runs, path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for run in runs:
        geometry_path = run.results_dir / "phase2_geometry.json"
        if not geometry_path.exists():
            continue
        layerwise = _load_json(geometry_path).get("layerwise_cka", {})
        if not layerwise:
            continue
        n_layers = max((len(values) for values in layerwise.values() if isinstance(values, list)), default=0)
        if n_layers < 2:
            continue
        for layer in range(n_layers):
            pair_values = {
                pair: float(values[layer])
                for pair, values in layerwise.items()
                if isinstance(values, list) and layer < len(values) and isinstance(values[layer], (int, float))
            }
            mean_pairwise = _nanmean(list(pair_values.values()))
            rows.append(
                {
                    "model": run.name,
                    "family": run.family,
                    "size_b": run.size_b,
                    "instruct": run.instruct,
                    "layer": layer,
                    "depth": layer / (n_layers - 1),
                    "mean_pairwise_cka": mean_pairwise,
                    "language_tom_cka": pair_values.get("language_vs_tom"),
                    "language_reasoning_cka": pair_values.get("language_vs_reasoning"),
                }
            )
    fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def _language_control_iou(run, key: str) -> float | None:
    values = []
    for pair, value in run.validated_iou.get(key, {}).items():
        domains = set(pair.split("_vs_"))
        if "language" in domains and domains & {"reasoning", "tom"} and isinstance(value, (int, float)):
            values.append(float(value))
    return _nanmean(values)


def _normalize_gate_row(row: dict[str, object]) -> dict[str, object]:
    out = dict(row)
    for key in (
        "baseline_accuracy",
        "baseline_mean_margin",
        "specific_drop",
        "random_drop_mean",
        "validated_effect",
        "random_p_value",
    ):
        out[key] = _optional_number(out.get(key))
    out["random_n"] = int(_optional_number(out.get("random_n")) or 0)
    for key in ("exact_prompt_overlap", "raw_text_overlap", "semantic_key_overlap"):
        out[key] = int(_optional_number(out.get(key)) or 0)
    for key in (
        "competence_pass",
        "scope_pass",
        "strict_causal_pass",
        "causal_pass",
        "scope_caveat",
        "behavior_validated",
        "substrate_pass",
        "primary_pass",
    ):
        out[key] = _as_bool(out.get(key))
    return out


def _optional_number(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def _format_gate_value(value: object) -> object:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return "" if not math.isfinite(value) else f"{value:.6g}"
    return value


def _domain_status_code(rows: list[dict[str, object]]) -> int:
    if not rows:
        return 0
    causal_rows = [row for row in rows if _causal_evidence_level(row) in {"strong", "supportive"}]
    if causal_rows and any(_as_bool(row.get("competence_pass")) for row in rows):
        return 4
    if causal_rows:
        return 3
    if any(_as_bool(row.get("competence_pass")) for row in rows):
        return 2
    return 1


def _best_gate_row(rows: list[dict[str, object]]) -> dict[str, object]:
    if not rows:
        return {}
    causal = [row for row in rows if _causal_evidence_level(row) in {"strong", "supportive"}]
    competent = [row for row in rows if _as_bool(row.get("competence_pass"))]
    candidates = causal or competent or rows
    return max(candidates, key=lambda row: _numeric_sort_key(row.get("validated_effect")))


def _causal_evidence_level(row: dict[str, object]) -> str:
    random_n = int(_optional_number(row.get("random_n")) or 0)
    p_value = _optional_number(row.get("random_p_value"))
    effect = _optional_number(row.get("validated_effect"))
    specific_drop = _optional_number(row.get("specific_drop"))
    if (
        random_n < BENCHMARK_MIN_RANDOM
        or p_value is None
        or effect is None
        or specific_drop is None
        or effect <= BENCHMARK_MIN_EFFECT
        or specific_drop <= 0
    ):
        return "weak"
    if p_value <= BENCHMARK_ALPHA:
        return "strong"
    if p_value <= BENCHMARK_SUPPORT_ALPHA:
        return "supportive"
    return "weak"


def _competence_tier(row: dict[str, object]) -> str:
    if _as_bool(row.get("competence_pass")):
        return "competent"
    accuracy = _optional_number(row.get("baseline_accuracy"))
    if accuracy is None:
        return "unknown"
    chance = 0.25 if str(row.get("domain")) == "emotion" else 0.50
    return "marginal" if accuracy >= chance else "non_competent"


def _numeric_sort_key(value: object) -> float:
    number = _optional_number(value)
    return float("-inf") if number is None else number


def _model_size(model: str) -> float:
    import re

    match = re.search(r"(\d+(?:\.\d+)?)B", model)
    if match:
        return float(match.group(1))
    match = re.search(r"E(\d+)B", model)
    if match:
        return float(match.group(1))
    return float("inf")


def _is_instruct_model(model: str) -> bool:
    lower = model.lower()
    return "instruct" in lower or lower.endswith("-it") or "-it_" in lower


def _model_family_rank(model: str) -> int:
    if model.startswith("Qwen2.5"):
        return 0
    if model.startswith("Llama-3.2"):
        return 1
    if model.startswith("Llama-3.1"):
        return 2
    if model.startswith("gemma"):
        return 3
    return 9


def _model_sort_tuple(model: str) -> tuple[int, float, int, str]:
    return (_model_family_rank(model), _model_size(model), int(_is_instruct_model(model)), model)


def _minmax_scores(values: list[object], *, lower_is_better: bool) -> list[float | None]:
    arr = np.asarray([np.nan if value is None else float(value) for value in values], dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return [None for _ in values]
    lo, hi = float(finite.min()), float(finite.max())
    if abs(hi - lo) < 1e-12:
        return [1.0 if np.isfinite(value) else None for value in arr]
    scores = (arr - lo) / (hi - lo)
    if lower_is_better:
        scores = 1.0 - scores
    return [float(value) if np.isfinite(value) else None for value in scores]


def _nanmean(values: list[object]) -> float | None:
    arr = np.asarray([np.nan if value is None else float(value) for value in values], dtype=float)
    return float(np.nanmean(arr)) if np.isfinite(arr).any() else None


def _nanmax(values: list[object]) -> float | None:
    arr = np.asarray([np.nan if value is None else float(value) for value in values], dtype=float)
    return float(np.nanmax(arr)) if np.isfinite(arr).any() else None


def _bootstrap_mean_ci(values: list[float], rng: np.random.Generator, n_boot: int = 20000) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 1:
        mean = float(arr[0])
        return mean, mean, mean
    draws = rng.choice(arr, size=(n_boot, arr.size), replace=True).mean(axis=1)
    mean = float(arr.mean())
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return mean, float(lo), float(hi)


def _qwen_vs_llama_exact_permutation(runs, metric: str) -> dict[str, float] | None:
    qwen = [
        _metric_value(run, metric)
        for run in runs
        if run.family == "Qwen2.5"
    ]
    llama = [
        _metric_value(run, metric)
        for run in runs
        if run.family in {"Llama-3.2", "Llama"}
    ]
    qwen = [float(v) for v in qwen if v is not None]
    llama = [float(v) for v in llama if v is not None]
    if not qwen or not llama:
        return None

    values = np.asarray(qwen + llama, dtype=float)
    qwen_n = len(qwen)
    obs = float(np.mean(qwen) - np.mean(llama))
    diffs = []
    all_idx = np.arange(values.size)
    for idx_tuple in combinations(range(values.size), qwen_n):
        idx = np.asarray(idx_tuple)
        mask = np.zeros(values.size, dtype=bool)
        mask[idx] = True
        diff = float(values[mask].mean() - values[~mask].mean())
        diffs.append(diff)
    null = np.asarray(diffs)
    eps = 1e-12
    return {
        "qwen_n": qwen_n,
        "llama_n": len(llama),
        "qwen_mean": float(np.mean(qwen)),
        "llama_mean": float(np.mean(llama)),
        "diff": obs,
        "p_qwen_lower": float(np.mean(null <= obs + eps)),
        "p_two_sided": float(np.mean(np.abs(null) >= abs(obs) - eps)),
    }


def plot_framework(figures_dir: Path) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8.8, 2.65))
    ax.axis("off")
    boxes = [
        ("Encoding\npredictivity", "Can model states predict\nneural responses?"),
        ("Functional\nlocalization", "Where is a candidate\nfunctional substrate?"),
        ("Causal\nvalidation", "Does intervention harm\nthe target function?"),
        ("Organization\nprofile", "How are substrates\ncoupled or dissociated?"),
    ]
    xs = np.linspace(0.09, 0.91, len(boxes))
    for i, (title, body) in enumerate(boxes):
        ax.text(
            xs[i],
            0.58,
            title,
            ha="center",
            va="center",
            weight="bold",
            bbox=dict(boxstyle="round,pad=0.35", fc="#f7f8fa", ec="#56616f", lw=0.9),
            transform=ax.transAxes,
        )
        ax.text(xs[i], 0.18, body, ha="center", va="center", color=AXIS_COLOR, fontsize=8, transform=ax.transAxes)
        if i < len(boxes) - 1:
            ax.annotate(
                "",
                xy=(xs[i + 1] - 0.095, 0.58),
                xytext=(xs[i] + 0.095, 0.58),
                arrowprops=dict(arrowstyle="->", lw=1.1, color="#56616f"),
                xycoords=ax.transAxes,
            )
    ax.text(
        0.5,
        0.96,
        "From encoding predictivity to functional organization profiles",
        ha="center",
        va="top",
        fontsize=10,
        weight="bold",
        transform=ax.transAxes,
    )
    _save(fig, figures_dir, "fig1_framework")


def plot_domain_gate_profile(rows: list[dict[str, object]], figures_dir: Path) -> None:
    if not rows:
        _plot_placeholder(
            figures_dir,
            "fig2_domain_gate_profile",
            "Four-domain gate profile",
            f"No {BENCHMARK_SUBDIR} benchmark gate rows found yet.",
        )
        return
    from matplotlib.colors import BoundaryNorm, ListedColormap

    plt = _plt()
    models = sorted({str(row["model"]) for row in rows}, key=_model_sort_tuple)
    matrix = np.zeros((len(models), len(DOMAINS)), dtype=float)
    lookup = {(str(row["model"]), str(row["domain"])): row for row in rows}
    for i, model in enumerate(models):
        for j, domain in enumerate(DOMAINS):
            matrix[i, j] = int(lookup.get((model, domain), {}).get("status_code", 0))

    cmap = ListedColormap([GATE_STATUS_COLORS[i] for i in range(5)])
    norm = BoundaryNorm(np.arange(-0.5, 5.5, 1), cmap.N)
    fig_h = max(3.2, 0.28 * len(models) + 1.3)
    fig, ax = plt.subplots(figsize=(7.4, fig_h))
    image = ax.imshow(matrix, cmap=cmap, norm=norm, aspect="auto")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            code = int(matrix[i, j])
            token = {0: "", 1: "W", 2: "C", 3: "S", 4: "B"}[code]
            row = lookup.get((models[i], DOMAINS[j]), {})
            if token and _as_bool(row.get("scope_caveat")):
                token = f"{token}!"
            ax.text(j, i, token, ha="center", va="center", fontsize=8, weight="bold", color="#17202a")
    ax.set_xticks(np.arange(len(DOMAINS)))
    ax.set_xticklabels([DOMAIN_LABELS[domain] for domain in DOMAINS])
    ax.set_yticks(np.arange(len(models)))
    ax.set_yticklabels([_compact_model_label(model) for model in models])
    ax.set_title("Domain-level validation profile")
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(-0.5, len(DOMAINS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(models), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    legend_handles = [
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=GATE_STATUS_COLORS[code], label=f"{token} {label}".strip(), markersize=8)
        for code, token, label in [
            (4, "B", "behavior-validated network"),
            (3, "S", "causally active substrate"),
            (2, "C", "competent, no localized causal support"),
            (1, "W", "weak/no clear evidence"),
            (0, "", "no final data"),
        ]
    ]
    ax.legend(handles=legend_handles, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.01))
    fig.text(
        0.10,
        0.02,
        f"Causal evidence uses positive effect over random controls with p <= {BENCHMARK_SUPPORT_ALPHA:.2f}; competence changes claim strength, not substrate existence. ! marks a scope caveat.",
        ha="left",
        va="bottom",
        fontsize=7.5,
        color="#4b5563",
    )
    fig.subplots_adjust(left=0.20, right=0.74, top=0.90, bottom=0.08)
    _save(fig, figures_dir, "fig2_domain_gate_profile")


def plot_domain_evidence_panels(rows: list[dict[str, object]], figures_dir: Path) -> None:
    if not rows:
        _plot_placeholder(
            figures_dir,
            "fig3_domain_evidence_panels",
            "Four-domain causal evidence",
            f"No {BENCHMARK_SUBDIR} benchmark gate rows found yet.",
        )
        return
    plt = _plt()
    models = sorted({str(row["model"]) for row in rows}, key=_model_sort_tuple)
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.2), sharex=False)
    for panel_i, (ax, domain) in enumerate(zip(axes.ravel(), DOMAINS)):
        domain_rows = [row for row in rows if str(row.get("domain")) == domain]
        by_model = defaultdict(list)
        for row in domain_rows:
            by_model[str(row["model"])].append(row)
        plot_rows = []
        for model in models:
            group = by_model.get(model)
            if not group:
                continue
            best = _best_gate_row(group)
            status_code = _domain_status_code(group)
            plot_rows.append((model, best, status_code))
        x = np.arange(len(plot_rows))
        effects = [
            float(row.get("validated_effect") or 0.0)
            for _, row, _ in plot_rows
        ]
        colors = [GATE_STATUS_COLORS[code] for _, _, code in plot_rows]
        ax.bar(x, effects, color=colors, edgecolor="white", linewidth=0.7, width=0.70)
        for i, (_, row, code) in enumerate(plot_rows):
            acc = row.get("baseline_accuracy")
            pval = row.get("random_p_value")
            label = ""
            if isinstance(acc, (int, float)):
                label += f"{acc:.2f}"
            if isinstance(pval, (int, float)) and pval <= BENCHMARK_ALPHA:
                label += "*" if label else "*"
            elif isinstance(pval, (int, float)) and pval <= BENCHMARK_SUPPORT_ALPHA:
                label += "+" if label else "+"
            if label:
                y = effects[i]
                ax.text(i, y + max(0.015, max(effects or [0]) * 0.025), label, ha="center", va="bottom", fontsize=6.8)
        ax.axhline(0, color="#8c98a4", lw=0.8)
        ax.set_title(f"{DOMAIN_LABELS[domain]} benchmark effect")
        ax.set_ylabel("Effect over random")
        ax.set_xticks(x)
        ax.set_xticklabels([_compact_model_label(model) for model, _, _ in plot_rows], rotation=48, ha="right")
        _panel_label(ax, chr(ord("A") + panel_i))
        _finish_axis(ax)
    handles = [
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=GATE_STATUS_COLORS[4], label="behavior-validated", markersize=8),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=GATE_STATUS_COLORS[3], label="causal substrate", markersize=8),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=GATE_STATUS_COLORS[2], label="competent, no localized causal support", markersize=8),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=GATE_STATUS_COLORS[1], label="weak/no clear evidence", markersize=8),
    ]
    fig.legend(handles=handles, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.00))
    fig.text(
        0.08,
        0.01,
        f"Numbers above bars are benchmark accuracy; * marks p <= {BENCHMARK_ALPHA:.2f}, + marks p <= {BENCHMARK_SUPPORT_ALPHA:.2f} for the selected method/k.",
        ha="left",
        va="bottom",
        fontsize=7.5,
        color="#4b5563",
    )
    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.17, hspace=0.46, wspace=0.25)
    _save(fig, figures_dir, "fig3_domain_evidence_panels")


def plot_domain_claim_map(rows: list[dict[str, object]], figures_dir: Path) -> None:
    if not rows:
        _plot_placeholder(
            figures_dir,
            "fig4_domain_claim_map",
            "Competence and causal evidence by domain",
            f"No {BENCHMARK_SUBDIR} benchmark profile rows found yet.",
        )
        return
    plt = _plt()
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.2), sharex=False, sharey=False)
    status_order = [4, 3, 2, 1]
    marker_by_status = {4: "o", 3: "s", 2: "^", 1: "x"}
    label_by_status = {
        4: "behavior-validated network",
        3: "causally active substrate",
        2: "behavior only",
        1: "weak/no clear evidence",
    }
    for panel_i, (ax, domain) in enumerate(zip(axes.ravel(), DOMAINS)):
        domain_rows = [row for row in rows if str(row.get("domain")) == domain]
        xs = [_optional_number(row.get("baseline_accuracy")) for row in domain_rows]
        ys = [_optional_number(row.get("validated_effect")) for row in domain_rows]
        finite_ys = [y for y in ys if y is not None]
        y_top = max(0.15, max(finite_ys, default=0.0) * 1.18)
        y_bottom = min(-0.04, min(finite_ys, default=0.0) * 1.12)
        competence_cutoff = float(DEFAULT_MIN_ACCURACY.get(domain, 0.60))
        ax.axvline(competence_cutoff, color="#8c98a4", lw=0.9, ls="--")
        ax.axhline(0, color="#8c98a4", lw=0.8)
        for status_code in status_order:
            subrows = [row for row in domain_rows if int(row.get("status_code", 0)) == status_code]
            if not subrows:
                continue
            x = [_optional_number(row.get("baseline_accuracy")) for row in subrows]
            y = [_optional_number(row.get("validated_effect")) for row in subrows]
            keep = [i for i, (xi, yi) in enumerate(zip(x, y)) if xi is not None and yi is not None]
            if not keep:
                continue
            ax.scatter(
                [x[i] for i in keep],
                [y[i] for i in keep],
                s=46,
                marker=marker_by_status[status_code],
                color=GATE_STATUS_COLORS[status_code],
                edgecolor="white" if marker_by_status[status_code] != "x" else GATE_STATUS_COLORS[status_code],
                linewidth=0.75,
                alpha=0.92,
                label=label_by_status[status_code],
                zorder=3,
            )
        highlight_rows = [
            row for row in domain_rows
            if int(row.get("status_code", 0)) in {3, 4}
            and _optional_number(row.get("baseline_accuracy")) is not None
            and _optional_number(row.get("validated_effect")) is not None
        ]
        highlight_rows = sorted(
            highlight_rows,
            key=lambda row: (
                int(row.get("status_code", 0)),
                _numeric_sort_key(row.get("validated_effect")),
            ),
            reverse=True,
        )[:4]
        for row in highlight_rows:
            ax.text(
                float(row["baseline_accuracy"]) + 0.006,
                float(row["validated_effect"]) + y_top * 0.012,
                _compact_model_label(str(row["model"])),
                fontsize=5.8,
                ha="left",
                va="bottom",
                color="#26313d",
            )
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(y_bottom, y_top)
        ax.set_title(DOMAIN_LABELS[domain])
        ax.set_xlabel("Benchmark accuracy")
        ax.set_ylabel("Effect over random")
        ax.text(
            competence_cutoff + 0.012,
            0.96,
            "competence cutoff",
            transform=ax.get_xaxis_transform(),
            ha="left",
            va="top",
            fontsize=6.5,
            color="#697586",
        )
        _panel_label(ax, chr(ord("A") + panel_i))
        _finish_axis(ax)
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker=marker_by_status[code],
            color="w",
            markerfacecolor=GATE_STATUS_COLORS[code],
            markeredgecolor=GATE_STATUS_COLORS[code],
            label=label_by_status[code],
            markersize=6.5,
            linewidth=0,
        )
        for code in status_order
    ]
    fig.legend(handles=handles, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.01))
    fig.text(
        0.08,
        0.012,
        "Each point is one model-domain winner. Causal evidence places a row on the substrate axis; benchmark accuracy determines whether the claim is behavior-validated.",
        ha="left",
        va="bottom",
        fontsize=7.5,
        color="#4b5563",
    )
    fig.subplots_adjust(left=0.08, right=0.985, top=0.87, bottom=0.11, hspace=0.42, wspace=0.30)
    _save(fig, figures_dir, "fig4_domain_claim_map")


def _plot_placeholder(figures_dir: Path, stem: str, title: str, message: str) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    ax.axis("off")
    ax.text(0.5, 0.62, title, ha="center", va="center", fontsize=12, weight="bold", transform=ax.transAxes)
    ax.text(0.5, 0.38, message, ha="center", va="center", fontsize=9, color="#4b5563", transform=ax.transAxes)
    _save(fig, figures_dir, stem)


def _compact_model_label(model: str) -> str:
    label = model
    label = label.replace("Qwen2.5-", "Q ")
    label = label.replace("Llama-3.2-", "L3.2 ")
    label = label.replace("Llama-3.1-", "L3.1 ")
    label = label.replace("Instruct", "I")
    label = label.replace("gemma-3-", "G3 ")
    label = label.replace("gemma-4-", "G4 ")
    label = label.replace("-pt", "")
    return label


def plot_cross_model_profile(runs, figures_dir: Path, *, stem: str = "fig2_cross_model_profile") -> None:
    plt = _plt()
    x = np.arange(len(runs))
    labels = [_short_label(run) for run in runs]
    fig, axes = plt.subplots(1, 3, figsize=(10.9, 3.15), sharex=True)
    panels = [
        ("Mean pairwise CKA", [run.cka_mean for run in runs], (0, 0.10)),
        ("Language-ToM CKA", [run.cka.get("language_vs_tom") for run in runs], (0, 0.16)),
        ("RSA domain structure", [run.rsa_rho for run in runs], (0.68, 0.77)),
    ]
    for panel_i, (ax, (title, values, ylim)) in enumerate(zip(axes, panels)):
        for family in sorted({run.family for run in runs}):
            idx = [i for i, run in enumerate(runs) if run.family == family and values[i] is not None]
            if idx:
                mean = float(np.mean([values[i] for i in idx]))
                ax.hlines(
                    mean,
                    min(idx) - 0.34,
                    max(idx) + 0.34,
                    color=FAMILY_COLORS.get(family, "#666666"),
                    linewidth=2.2,
                    alpha=0.55,
                    zorder=2,
                )
        for i, (run, value) in enumerate(zip(runs, values)):
            if value is None:
                continue
            ax.scatter(
                i,
                value,
                s=44,
                marker=_marker(run),
                color=_family_color(run),
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
            )
        _panel_label(ax, chr(ord("A") + panel_i))
        if title == "RSA domain structure":
            best = []
            for run in runs:
                rsa = _load_json(run.results_dir / "summary.json").get("rsa_best_layer", {})
                best.append(rsa.get("rsa_spearman"))
            ax.scatter(
                x,
                best,
                s=18,
                marker="_",
                color="#20252b",
                linewidth=1.3,
                label="best layer",
                zorder=4,
            )
            ax.legend(frameon=False, loc="lower right")
        ax.set_title(title)
        ax.set_ylim(*ylim)
        _finish_axis(ax)
    axes[0].set_ylabel("Similarity")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=50, ha="right")
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=FAMILY_COLORS["Qwen2.5"], label="Qwen base", markersize=6),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor=FAMILY_COLORS["Qwen2.5"], label="Qwen instruct", markersize=6),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=FAMILY_COLORS["Llama-3.2"], label="L3.2 base", markersize=6),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor=FAMILY_COLORS["Llama-3.2"], label="L3.2 instruct", markersize=6),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=FAMILY_COLORS["Llama"], label="L3.1 base", markersize=6),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor=FAMILY_COLORS["Llama"], label="L3.1 instruct", markersize=6),
        plt.Line2D([0], [0], color="#444444", linewidth=2.0, alpha=0.55, label="family mean"),
    ]
    fig.legend(handles=handles, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.05))
    fig.subplots_adjust(left=0.06, right=0.99, top=0.78, bottom=0.30, wspace=0.30)
    _save(fig, figures_dir, stem)


def plot_family_cka_statistics(runs, family_stats: dict[str, dict[str, float]], figures_dir: Path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.9), sharey=False)
    families = ["Qwen2.5", "Llama-3.2", "Llama"]
    x = np.arange(len(families))

    for panel_i, (ax, (metric, label)) in enumerate(zip(axes, CKA_STAT_METRICS)):
        means, lows, highs = [], [], []
        for family in families:
            stat = family_stats[f"{metric}:{family}:mean"]
            means.append(stat["mean"])
            lows.append(stat["mean"] - stat["ci_low"])
            highs.append(stat["ci_high"] - stat["mean"])
        colors = [FAMILY_COLORS[family] for family in families]
        ax.bar(x, means, yerr=[lows, highs], color=colors, alpha=0.86, capsize=3, width=0.62, edgecolor="white", linewidth=0.8)
        for i, family in enumerate(families):
            values = [
                _metric_value(run, metric)
                for run in runs
                if run.family == family and _metric_value(run, metric) is not None
            ]
            jitter = np.linspace(-0.12, 0.12, len(values)) if values else []
            ax.scatter(
                np.full(len(values), i) + jitter,
                values,
                s=18,
                color="#232a31",
                alpha=0.65,
                linewidth=0,
                zorder=4,
            )
        perm = family_stats[f"{metric}:qwen_vs_llama"]
        ax.text(
            0.02,
            0.96,
            f"Qwen-Llama = {perm['diff']:.3f}\nperm. {_format_p(perm['p_qwen_lower'])}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.2,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#c8ced6", lw=0.6, alpha=0.92),
        )
        _panel_label(ax, chr(ord("A") + panel_i))
        ax.set_title(label)
        ax.set_xticks(x)
        ax.set_xticklabels([_family_label(family) for family in families], rotation=18, ha="right")
        ax.set_ylim(0, max(0.16, max(means) * 1.45))
        ax.set_ylabel("CKA")
        _finish_axis(ax)

    fig.subplots_adjust(left=0.08, right=0.985, top=0.83, bottom=0.24, wspace=0.34)
    _save(fig, figures_dir, "fig5_family_cka_statistics")


def _format_p(value: float) -> str:
    if value < 0.001:
        return "p<.001"
    return f"p={value:.3f}".replace("0.", ".")


def plot_language_scorecard(rows: list[dict[str, object]], figures_dir: Path) -> None:
    if not rows:
        return
    plt = _plt()
    clean_rows = [
        row for row in rows
        if isinstance(row.get("language_scorecard"), (int, float)) and math.isfinite(float(row["language_scorecard"]))
    ]
    if not clean_rows:
        return
    clean_rows = sorted(clean_rows, key=lambda row: float(row["language_scorecard"]))
    y = np.arange(len(clean_rows))
    scores = np.asarray([float(row["language_scorecard"]) for row in clean_rows])
    labels = [str(row["label"]) for row in clean_rows]
    colors = [FAMILY_COLORS.get(str(row["family"]), "#666666") for row in clean_rows]

    fig, ax = plt.subplots(figsize=(8.3, 4.9))
    ax.barh(y, scores, color=colors, alpha=0.78, edgecolor="white", linewidth=0.7, height=0.62)
    component_specs = [
        ("score_repr_separation", "repr. separation", "#1d3557", "o"),
        ("score_sparse_overlap", "sparse overlap", "#457b9d", "s"),
        ("score_target_relevance", "target relevance", "#e76f51", "D"),
    ]
    for key, label, color, marker in component_specs:
        values = [
            float(row[key]) if isinstance(row.get(key), (int, float)) and math.isfinite(float(row[key])) else np.nan
            for row in clean_rows
        ]
        ax.scatter(values, y, s=22, color=color, marker=marker, label=label, zorder=4, edgecolor="white", linewidth=0.35)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 1.04)
    ax.set_xlabel("Normalized score within completed model set")
    ax.set_title("Language-focused scorecard, not a global brain score")
    handles = [
        plt.Line2D([0], [0], color=FAMILY_COLORS["Qwen2.5"], lw=6, alpha=0.78, label="Qwen2.5"),
        plt.Line2D([0], [0], color=FAMILY_COLORS["Llama-3.2"], lw=6, alpha=0.78, label="Llama-3.2"),
        plt.Line2D([0], [0], color=FAMILY_COLORS["Llama"], lw=6, alpha=0.78, label="Llama-3.1"),
    ]
    handles.extend(ax.get_legend_handles_labels()[0])
    labels_out = ["Qwen2.5", "Llama-3.2", "Llama-3.1"] + [spec[1] for spec in component_specs]
    ax.legend(handles, labels_out, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.50), ncol=1)
    _finish_axis(ax)
    fig.text(
        0.22,
        0.03,
        "Higher means lower Language-ToM/MD CKA, lower t-test overlap with controls, and stronger target effect.",
        ha="left",
        va="bottom",
        fontsize=7.2,
        color="#4b5563",
    )
    fig.subplots_adjust(left=0.20, right=0.78, top=0.88, bottom=0.16)
    _save(fig, figures_dir, "fig6_language_scorecard")


def plot_family_layerwise_cka(rows: list[dict[str, object]], figures_dir: Path) -> None:
    if not rows:
        return
    plt = _plt()
    families = ["Qwen2.5", "Llama-3.2", "Llama"]
    metrics = [
        ("mean_pairwise_cka", "Mean pairwise CKA"),
        ("language_tom_cka", "Language-ToM CKA"),
    ]
    grid = np.linspace(0.0, 1.0, 80)
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.05), sharex=True)
    for panel_i, (ax, (metric, title)) in enumerate(zip(axes, metrics)):
        ymax = 0.0
        for family in families:
            by_model: dict[str, list[tuple[float, float]]] = defaultdict(list)
            for row in rows:
                if row.get("family") != family:
                    continue
                value = row.get(metric)
                depth = row.get("depth")
                if not isinstance(value, (int, float)) or not isinstance(depth, (int, float)):
                    continue
                if not math.isfinite(float(value)) or not math.isfinite(float(depth)):
                    continue
                by_model[str(row["model"])].append((float(depth), float(value)))
            curves = []
            for points in by_model.values():
                points = sorted(points)
                if len(points) < 2:
                    continue
                xp = np.asarray([point[0] for point in points])
                fp = np.asarray([point[1] for point in points])
                curves.append(np.interp(grid, xp, fp))
            if not curves:
                continue
            arr = np.vstack(curves)
            mean = arr.mean(axis=0)
            sem = arr.std(axis=0, ddof=1) / math.sqrt(arr.shape[0]) if arr.shape[0] > 1 else np.zeros_like(mean)
            color = FAMILY_COLORS.get(family, "#666666")
            ax.plot(grid, mean, color=color, lw=1.8, label=_family_label(family))
            ax.fill_between(grid, mean - 1.96 * sem, mean + 1.96 * sem, color=color, alpha=0.14, linewidth=0)
            ymax = max(ymax, float(np.nanmax(mean + 1.96 * sem)))
        ax.set_title(title)
        ax.set_xlabel("Normalized layer depth")
        ax.set_ylim(0, max(0.08, ymax * 1.15))
        _panel_label(ax, chr(ord("A") + panel_i))
        _finish_axis(ax)
    axes[0].set_ylabel("CKA")
    axes[1].legend(frameon=False, loc="upper right")
    fig.subplots_adjust(left=0.08, right=0.985, top=0.84, bottom=0.22, wspace=0.30)
    _save(fig, figures_dir, "fig7_family_layerwise_cka")


def plot_localizer_profile(runs, figures_dir: Path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.15))

    ax = axes[0]
    positions = {"t_test_pairwise": 0, "dim_pairwise": 1, "cross_method": 2}
    labels = ["t-test\nbetween domains", "DiM\nbetween domains", "t-test vs DiM\nsame domain"]
    for key, pos in positions.items():
        values = [_mean_iou(run, key) for run in runs]
        values = [v for v in values if v is not None]
        ax.boxplot(
            values,
            positions=[pos],
            widths=0.45,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color=AXIS_COLOR, linewidth=1.1),
            boxprops=dict(facecolor="#f5f6f8", color="#697586", linewidth=0.9),
            whiskerprops=dict(color="#697586", linewidth=0.8),
            capprops=dict(color="#697586", linewidth=0.8),
        )
        jitter = np.linspace(-0.12, 0.12, len(values)) if values else []
        ax.scatter(np.array([pos] * len(values)) + jitter, values, s=22, color="#455a64", alpha=0.75, zorder=3)
    ax.set_xticks(list(positions.values()))
    ax.set_xticklabels(["t-test\ncross-domain", "DiM\ncross-domain", "same-domain\nlocalizer\nagreement"], fontsize=7)
    ax.set_ylabel("Mean IoU at adaptive k")
    ax.set_title("Validated-substrate overlap")
    ax.set_ylim(bottom=0)
    _panel_label(ax, "A")
    _finish_axis(ax)

    ax = axes[1]
    xs, ys, colors = [], [], []
    for run in runs:
        for domain in DOMAINS:
            x = _adaptive_value(run, "t_test", domain, "target_effect")
            y = _adaptive_value(run, "dim", domain, "target_effect")
            if x is None or y is None:
                continue
            xs.append(x)
            ys.append(y)
            colors.append(_family_color(run))
    limit = max(1.0, np.nanmax(xs + ys))
    ax.plot([0, limit], [0, limit], "--", lw=1, color="#8c98a4")
    ax.scatter(xs, ys, s=26, c=colors, alpha=0.78, edgecolor="white", linewidth=0.4)
    ax.set_xlim(0, limit * 1.03)
    ax.set_ylim(0, limit * 1.03)
    ax.set_xlabel("t-test target effect")
    ax.set_ylabel("DiM target effect")
    ax.set_title("Causal effect above random")
    ax.grid(color=GRID_COLOR, linewidth=0.7, alpha=0.75)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    _panel_label(ax, "B")

    ax = axes[2]
    vals = [
        _target_values(runs, "t_test"),
        _target_values(runs, "dim"),
        _ic_values(runs, "t_test"),
        _ic_values(runs, "dim"),
    ]
    bp = ax.boxplot(vals, widths=0.5, patch_artist=True, showfliers=False)
    for patch, color in zip(bp["boxes"], [METHOD_COLORS["t_test"], METHOD_COLORS["dim"], METHOD_COLORS["t_test"], METHOD_COLORS["dim"]]):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
        patch.set_edgecolor("#44505c")
    ax.axhline(0, color="#8c98a4", lw=0.9)
    ax.set_xticklabels(["t-test\ntarget", "DiM\ntarget", "t-test\nIC", "DiM\nIC"])
    ax.set_title("Target validation vs. IC")
    ax.set_ylabel("Effect size")
    _panel_label(ax, "C")
    _finish_axis(ax)

    fig.subplots_adjust(left=0.07, right=0.99, top=0.83, bottom=0.27, wspace=0.34)
    _save(fig, figures_dir, "fig3_localizer_profile")


def plot_component_example(
    results_dir: Path,
    figures_dir: Path,
    *,
    stem: str = "fig4_component_profile_qwen3b",
) -> None:
    plt = _plt()
    path = results_dir / "component_localization" / "component_localization.json"
    if not path.exists():
        return
    data = _load_json(path)
    peak = np.full((len(DOMAINS), len(COMPONENTS)), np.nan)
    concentration = np.full_like(peak, np.nan, dtype=float)
    for i, domain in enumerate(DOMAINS):
        for j, comp in enumerate(COMPONENTS):
            payload = data.get(domain, {}).get(comp, {})
            layers = payload.get("per_layer", {})
            if layers:
                best_layer, best_row = max(layers.items(), key=lambda item: item[1].get("mean_top1pct", float("-inf")))
                peak[i, j] = float(best_layer)
                concentration[i, j] = _top100_layer_share(payload, int(best_layer))
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 2.85))
    im0 = axes[0].imshow(peak, cmap=SEQUENTIAL_CMAP, aspect="auto")
    _annotate_image_matrix(axes[0], peak, im0, fmt="{:.0f}")
    axes[0].set_title("Peak layer")
    im1 = axes[1].imshow(concentration, cmap=OVERLAP_CMAP, vmin=0, vmax=1, aspect="auto")
    _annotate_image_matrix(axes[1], concentration, im1, fmt="{:.0f}%", display_scale=100.0)
    axes[1].set_title("Top-100 units in peak layer")
    for ax in axes:
        ax.set_xticks(np.arange(len(COMPONENTS)))
        ax.set_xticklabels([COMPONENT_LABELS[c] for c in COMPONENTS], rotation=35, ha="right")
        ax.set_yticks(np.arange(len(DOMAINS)))
        ax.set_yticklabels([DOMAIN_LABELS[d] for d in DOMAINS])
        ax.tick_params(length=0)
    _panel_label(axes[0], "A")
    _panel_label(axes[1], "B")
    fig.colorbar(im0, ax=axes[0], fraction=0.042, pad=0.025, label="Layer")
    fig.colorbar(im1, ax=axes[1], fraction=0.042, pad=0.025, label="Share")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.30, wspace=0.35)
    _save(fig, figures_dir, stem)


def _top100_layer_share(payload: dict, layer: int) -> float:
    ranking = payload.get("global_ranking", [])[:100]
    if not ranking:
        return float("nan")
    return sum(1 for row in ranking if int(row[0]) == layer) / len(ranking)


def _annotate_image_matrix(
    ax,
    matrix: np.ndarray,
    image,
    *,
    fmt: str,
    display_scale: float = 1.0,
) -> None:
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            if np.isfinite(value):
                ax.text(
                    j,
                    i,
                    fmt.format(value * display_scale),
                    ha="center",
                    va="center",
                    color=_contrast_text_color(image, value),
                    fontsize=8,
                )


def _contrast_text_color(image, value: float) -> str:
    rgba = image.cmap(image.norm(value))
    luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
    return "white" if luminance < 0.48 else "#17202a"


def _load_json(path: Path) -> dict:
    import json

    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
