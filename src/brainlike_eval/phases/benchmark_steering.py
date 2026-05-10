from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from brainlike_eval.data.loaders import CATEGORIES, load_benchmark_sets
from brainlike_eval.evaluation import evaluate_forced_choice_samples
from brainlike_eval.io import ensure_dir, save_json
from brainlike_eval.phases.benchmark import (
    _drop,
    _labeled_benchmark_samples,
    _load_requested_localizers,
    _overlap_audit,
    _require_layer_unit_methods,
    _score_summary,
)
from brainlike_eval.phases.causal import (
    LayerUnitAdditiveSteering,
    normalize_layer_units,
    rank_layer_units,
    steering_values_by_layer_unit,
)


def run_benchmark_steering_validation(
    model,
    tokenizer,
    config: dict,
    localizer_hs: dict[str, np.ndarray],
    analysis_hs: dict[str, np.ndarray],
    output_dir: str | Path,
    *,
    domains: list[str] | None = None,
    localizer_methods: list[str] | None = None,
    k_values: list[int] | None = None,
    alphas: list[float] | None = None,
    max_length: int = 1024,
    batch_size: int = 4,
    choice_normalization: str = "avg_logprob",
    score_metric: str = "mean_margin",
    max_eval_samples: int | None = None,
    normalize_direction: bool = False,
    debug: bool = False,
) -> dict:
    """Apply signed localizer steering directions and score benchmark behavior.

    This is the benchmark-behavior counterpart of loss-steering.
    The existing loss-steering endpoint remains useful for held-out localizer
    target/control loss. This endpoint asks whether steering a domain direction
    has a benchmark-behavior effect, and whether that effect is stronger on the
    steered domain than on off-target benchmark domains.
    """
    del analysis_hs  # Kept for signature symmetry with other validation phases.
    domains = domains or CATEGORIES
    localizer_methods = localizer_methods or ["layer_unit_abs_t"]
    _require_layer_unit_methods(localizer_methods)
    if score_metric not in {"mean_margin", "accuracy"}:
        raise ValueError(f"Unsupported score metric: {score_metric}")
    for domain in domains:
        if domain not in CATEGORIES:
            raise ValueError(f"Unsupported domain: {domain}")
        if f"{domain}_target" not in localizer_hs or f"{domain}_control" not in localizer_hs:
            raise KeyError(f"Missing localizer hidden states for domain {domain!r}.")

    first_target = localizer_hs[f"{domains[0]}_target"]
    n_layers = first_target.shape[1]
    width = first_target.shape[2]
    k_values = k_values or [10, 50, 100, 200, 500]
    k_values = [int(k) for k in k_values if 0 < int(k) <= n_layers * width]
    if not k_values:
        raise ValueError(f"No valid k values for hidden states with {n_layers} layers and width {width}.")
    alphas = [float(alpha) for alpha in (alphas or [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0])]

    benchmark_sets = load_benchmark_sets(config, debug=debug, domains=domains)
    localizer_samples = _load_requested_localizers(config, domains, debug=debug)
    benchmark_samples: dict[str, list] = {}
    baselines: dict[str, dict] = {}
    result_domains: dict[str, dict] = {}
    for domain in domains:
        samples = _labeled_benchmark_samples(domain, benchmark_sets.get(domain, []), max_eval_samples=max_eval_samples)
        benchmark_samples[domain] = samples
        audit = _overlap_audit(domain, localizer_samples[domain], samples)
        baselines[domain] = evaluate_forced_choice_samples(
            model,
            tokenizer,
            domain,
            samples,
            max_length=max_length,
            batch_size=batch_size,
            normalize=choice_normalization,
            keep_examples=20,
        )
        result_domains[domain] = {
            "benchmark_n": len(samples),
            "validation_scope": audit["validation_scope"],
            "overlap_audit": audit,
            "baseline": baselines[domain],
        }

    result: dict = {
        "validation": "benchmark_steering",
        "description": (
            "For each steering domain A, select units from A's localizer, add "
            "alpha times the target-minus-control direction, and evaluate every "
            "benchmark domain. score_delta is steered minus baseline; abs_delta "
            "captures controllability; drop captures impairment."
        ),
        "localizer_methods": localizer_methods,
        "k_values": k_values,
        "alphas": alphas,
        "choice_normalization": choice_normalization,
        "score_metric": score_metric,
        "max_eval_samples": max_eval_samples,
        "normalize_direction": normalize_direction,
        "domains": result_domains,
        "methods": {},
    }

    for method in localizer_methods:
        method_result = {"steering_domains": {}}
        for steer_domain in domains:
            order, scores = rank_layer_units(localizer_hs, steer_domain, method=method)
            max_k = order.shape[0]
            domain_result = {
                "score_summary": _score_summary(scores),
                "sweep": {},
            }
            for k in k_values:
                if k > max_k:
                    continue
                units = normalize_layer_units(order[:k])
                values_by_layer = steering_values_by_layer_unit(
                    localizer_hs,
                    steer_domain,
                    units,
                    normalize=normalize_direction,
                )
                row = _benchmark_steering_curve(
                    model,
                    tokenizer,
                    benchmark_samples,
                    baselines,
                    steer_domain=steer_domain,
                    units=units,
                    values_by_layer=values_by_layer,
                    alphas=alphas,
                    score_metric=score_metric,
                    max_length=max_length,
                    batch_size=batch_size,
                    choice_normalization=choice_normalization,
                    eval_domains=domains,
                )
                row["k"] = k
                domain_result["sweep"][str(k)] = row
            method_result["steering_domains"][steer_domain] = domain_result
        result["methods"][method] = method_result

    out_dir = ensure_dir(output_dir)
    save_json(result, out_dir / "benchmark_steering.json")
    _write_benchmark_steering_summary_csv(result, out_dir / "benchmark_steering_summary.csv")
    return result


def _benchmark_steering_curve(
    model,
    tokenizer,
    benchmark_samples: dict[str, list],
    baselines: dict[str, dict],
    *,
    steer_domain: str,
    units: list[tuple[int, int]],
    values_by_layer: dict[int, dict[str, np.ndarray]],
    alphas: list[float],
    score_metric: str,
    max_length: int,
    batch_size: int,
    choice_normalization: str,
    eval_domains: list[str],
) -> dict:
    curve = []
    for alpha in alphas:
        if abs(float(alpha)) == 0.0:
            steered = baselines
        else:
            with LayerUnitAdditiveSteering(model, units, values_by_layer, alpha=float(alpha)):
                steered = {
                    eval_domain: evaluate_forced_choice_samples(
                        model,
                        tokenizer,
                        eval_domain,
                        samples,
                        max_length=max_length,
                        batch_size=batch_size,
                        normalize=choice_normalization,
                    )
                    for eval_domain, samples in benchmark_samples.items()
                }
        curve.append(
            _alpha_row(
                baselines,
                steered,
                steer_domain=steer_domain,
                alpha=float(alpha),
                score_metric=score_metric,
                eval_domains=eval_domains,
            )
        )

    layer_counts: dict[str, int] = {}
    for layer, _dim in units:
        key = str(int(layer))
        layer_counts[key] = layer_counts.get(key, 0) + 1
    best_abs = max(curve, key=lambda row: abs(float(row["target_score_delta"])))
    best_specific = max(curve, key=lambda row: float(row["abs_specificity_ic"]))
    return {
        "curve": curve,
        "best_target_abs_alpha": float(best_abs["alpha"]),
        "best_target_abs_delta": float(best_abs["target_abs_delta"]),
        "best_abs_specificity_alpha": float(best_specific["alpha"]),
        "best_abs_specificity_ic": float(best_specific["abs_specificity_ic"]),
        "layer_unit_counts": layer_counts,
    }


def _alpha_row(
    baselines: dict[str, dict],
    steered: dict[str, dict],
    *,
    steer_domain: str,
    alpha: float,
    score_metric: str,
    eval_domains: list[str],
) -> dict:
    eval_payload = {}
    score_deltas = {}
    drops = {}
    for eval_domain in eval_domains:
        baseline = baselines[eval_domain]
        steered_result = steered[eval_domain]
        score_delta = float(steered_result[score_metric]) - float(baseline[score_metric])
        drop = _drop(baseline, steered_result, score_metric)
        score_deltas[eval_domain] = score_delta
        drops[eval_domain] = drop
        eval_payload[eval_domain] = {
            "metric": score_metric,
            "baseline_score": float(baseline[score_metric]),
            "steered_score": float(steered_result[score_metric]),
            "score_delta": score_delta,
            "abs_delta": abs(score_delta),
            "drop": drop,
            "baseline_accuracy": float(baseline["accuracy"]),
            "steered_accuracy": float(steered_result["accuracy"]),
            "baseline_mean_margin": float(baseline["mean_margin"]),
            "steered_mean_margin": float(steered_result["mean_margin"]),
        }
    metrics = _steering_specificity_metrics(score_deltas, drops, steer_domain, eval_domains)
    return {
        "alpha": float(alpha),
        "target_domain": steer_domain,
        "eval_domains": eval_payload,
        "score_deltas": {domain: float(delta) for domain, delta in score_deltas.items()},
        "drops": {domain: float(drop) for domain, drop in drops.items()},
        **metrics,
    }


def _steering_specificity_metrics(
    score_deltas: dict[str, float],
    drops: dict[str, float],
    steer_domain: str,
    eval_domains: list[str],
) -> dict:
    target_delta = float(score_deltas[steer_domain])
    target_abs_delta = abs(target_delta)
    target_drop = float(drops[steer_domain])
    off_delta = [float(score_deltas[domain]) for domain in eval_domains if domain != steer_domain]
    off_abs = [abs(delta) for delta in off_delta]
    off_drop = [float(drops[domain]) for domain in eval_domains if domain != steer_domain]
    off_delta_mean = float(np.mean(off_delta)) if off_delta else 0.0
    off_abs_mean = float(np.mean(off_abs)) if off_abs else 0.0
    off_drop_mean = float(np.mean(off_drop)) if off_drop else 0.0
    return {
        "target_score_delta": target_delta,
        "target_abs_delta": target_abs_delta,
        "target_drop": target_drop,
        "off_target_mean_score_delta": off_delta_mean,
        "off_target_mean_abs_delta": off_abs_mean,
        "off_target_mean_drop": off_drop_mean,
        "signed_specificity_ic": target_delta - off_delta_mean,
        "abs_specificity_ic": target_abs_delta - off_abs_mean,
        "drop_specificity_ic": target_drop - off_drop_mean,
        "target_controllable": bool(target_abs_delta > 0),
        "abs_specific": bool(target_abs_delta > off_abs_mean),
        "drop_specific": bool(target_drop > 0 and target_drop > off_drop_mean),
    }


def _write_benchmark_steering_summary_csv(result: dict, path: Path) -> None:
    fieldnames = [
        "method",
        "steer_domain",
        "k",
        "alpha",
        "eval_domain",
        "score_delta",
        "abs_delta",
        "drop",
        "baseline_score",
        "steered_score",
        "baseline_accuracy",
        "steered_accuracy",
        "target_score_delta",
        "target_abs_delta",
        "target_drop",
        "off_target_mean_score_delta",
        "off_target_mean_abs_delta",
        "off_target_mean_drop",
        "signed_specificity_ic",
        "abs_specificity_ic",
        "drop_specificity_ic",
        "abs_specific",
        "drop_specific",
        "benchmark_n",
        "validation_scope",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for method, method_result in result.get("methods", {}).items():
            for steer_domain, steer_result in method_result.get("steering_domains", {}).items():
                for k, row in steer_result.get("sweep", {}).items():
                    for curve_row in row.get("curve", []):
                        for eval_domain, eval_row in curve_row.get("eval_domains", {}).items():
                            domain_meta = result.get("domains", {}).get(eval_domain, {})
                            writer.writerow(
                                {
                                    "method": method,
                                    "steer_domain": steer_domain,
                                    "k": k,
                                    "alpha": curve_row.get("alpha"),
                                    "eval_domain": eval_domain,
                                    "score_delta": eval_row.get("score_delta"),
                                    "abs_delta": eval_row.get("abs_delta"),
                                    "drop": eval_row.get("drop"),
                                    "baseline_score": eval_row.get("baseline_score"),
                                    "steered_score": eval_row.get("steered_score"),
                                    "baseline_accuracy": eval_row.get("baseline_accuracy"),
                                    "steered_accuracy": eval_row.get("steered_accuracy"),
                                    "target_score_delta": curve_row.get("target_score_delta"),
                                    "target_abs_delta": curve_row.get("target_abs_delta"),
                                    "target_drop": curve_row.get("target_drop"),
                                    "off_target_mean_score_delta": curve_row.get("off_target_mean_score_delta"),
                                    "off_target_mean_abs_delta": curve_row.get("off_target_mean_abs_delta"),
                                    "off_target_mean_drop": curve_row.get("off_target_mean_drop"),
                                    "signed_specificity_ic": curve_row.get("signed_specificity_ic"),
                                    "abs_specificity_ic": curve_row.get("abs_specificity_ic"),
                                    "drop_specificity_ic": curve_row.get("drop_specificity_ic"),
                                    "abs_specific": curve_row.get("abs_specific"),
                                    "drop_specific": curve_row.get("drop_specific"),
                                    "benchmark_n": domain_meta.get("benchmark_n"),
                                    "validation_scope": domain_meta.get("validation_scope"),
                                }
                            )
