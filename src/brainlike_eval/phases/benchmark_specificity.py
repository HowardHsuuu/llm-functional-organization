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
    _stable_domain_offset,
)
from brainlike_eval.phases.causal import (
    LayerUnitMeanAblation,
    mean_values_by_layer_unit,
    normalize_layer_units,
    random_layer_units_like,
    rank_layer_units,
)


def run_benchmark_specificity_validation(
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
    n_random: int = 0,
    random_control: str = "target",
    max_length: int = 1024,
    batch_size: int = 4,
    choice_normalization: str = "avg_logprob",
    score_metric: str = "mean_margin",
    max_eval_samples: int | None = None,
    seed: int = 42,
    debug: bool = False,
) -> dict:
    """Measure benchmark-domain dissociation for localized layer-unit substrates.

    This endpoint is deliberately distinct from benchmark-ablation validation.
    Benchmark-ablation asks whether a domain substrate hurts its own benchmark
    more than layer-matched random units. Benchmark-specificity asks whether ablating a
    domain substrate hurts its own benchmark more than the other benchmark
    domains. The former is localizer enrichment; the latter is specificity.
    """
    domains = domains or CATEGORIES
    localizer_methods = localizer_methods or ["layer_unit_abs_t"]
    _require_layer_unit_methods(localizer_methods)
    if n_random < 0:
        raise ValueError("--n-random must be >= 0 for benchmark specificity.")
    if random_control not in {"target", "all"}:
        raise ValueError("--random-control must be 'target' or 'all'.")
    if score_metric not in {"mean_margin", "accuracy"}:
        raise ValueError(f"Unsupported score metric: {score_metric}")
    for domain in domains:
        if domain not in CATEGORIES:
            raise ValueError(f"Unsupported domain: {domain}")
        if f"{domain}_target" not in localizer_hs or f"{domain}_control" not in localizer_hs:
            raise KeyError(f"Missing localizer hidden states for domain {domain!r}.")

    n_layers = next(iter(analysis_hs.values())).shape[1]
    width = next(iter(analysis_hs.values())).shape[2]
    k_values = k_values or [10, 50, 100, 200, 500]
    k_values = [int(k) for k in k_values if 0 < int(k) <= n_layers * width]
    if not k_values:
        raise ValueError(f"No valid k values for hidden states with {n_layers} layers and width {width}.")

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
        "validation": "benchmark_specificity",
        "description": (
            "For each ablation domain A, select units from A's localizer, ablate "
            "them, and evaluate every benchmark domain B. specificity_ic is "
            "drop(A->A) minus the mean off-target drop(A->B, B != A). This tests "
            "cross-domain dissociation, not target-over-random enrichment."
        ),
        "localizer_methods": localizer_methods,
        "k_values": k_values,
        "n_random": n_random,
        "random_control": random_control if n_random else "none",
        "choice_normalization": choice_normalization,
        "score_metric": score_metric,
        "max_eval_samples": max_eval_samples,
        "seed": seed,
        "domains": result_domains,
        "methods": {},
    }

    for method in localizer_methods:
        method_result = {"ablation_domains": {}}
        for ablate_domain in domains:
            order, scores = rank_layer_units(localizer_hs, ablate_domain, method=method)
            max_k = order.shape[0]
            domain_result = {
                "score_summary": _score_summary(scores),
                "sweep": {},
            }
            for k in k_values:
                if k > max_k:
                    continue
                units = normalize_layer_units(order[:k])
                means = mean_values_by_layer_unit(analysis_hs, units)
                with LayerUnitMeanAblation(model, units, means):
                    ablated = {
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
                row = _specificity_row(
                    baselines,
                    ablated,
                    ablate_domain=ablate_domain,
                    units=units,
                    score_metric=score_metric,
                    eval_domains=domains,
                )
                if n_random:
                    rng = np.random.RandomState(seed + 10_000 * _stable_domain_offset(ablate_domain) + k)
                    row.update(
                        _random_specificity_summary(
                            model,
                            tokenizer,
                            benchmark_samples,
                            baselines,
                            analysis_hs,
                            units,
                            ablate_domain=ablate_domain,
                            width=width,
                            n_random=n_random,
                            random_control=random_control,
                            score_metric=score_metric,
                            max_length=max_length,
                            batch_size=batch_size,
                            choice_normalization=choice_normalization,
                            rng=rng,
                        )
                    )
                    if row.get("random_target_drop_mean") is not None:
                        row["target_enrichment_over_random"] = (
                            row["target_drop"] - row["random_target_drop_mean"]
                        )
                row["k"] = k
                domain_result["sweep"][str(k)] = row
            method_result["ablation_domains"][ablate_domain] = domain_result
        result["methods"][method] = method_result

    out_dir = ensure_dir(output_dir)
    save_json(result, out_dir / "benchmark_specificity.json")
    _write_specificity_summary_csv(result, out_dir / "benchmark_specificity_summary.csv")
    return result


def _specificity_row(
    baselines: dict[str, dict],
    ablated: dict[str, dict],
    *,
    ablate_domain: str,
    units: list[tuple[int, int]],
    score_metric: str,
    eval_domains: list[str],
) -> dict:
    eval_payload = {}
    drops = {}
    for eval_domain in eval_domains:
        drop = _drop(baselines[eval_domain], ablated[eval_domain], score_metric)
        drops[eval_domain] = drop
        eval_payload[eval_domain] = _eval_domain_payload(
            baselines[eval_domain],
            ablated[eval_domain],
            drop=drop,
            score_metric=score_metric,
        )
    specificity = _specificity_metrics(drops, ablate_domain, eval_domains)
    layer_counts: dict[str, int] = {}
    for layer, _dim in units:
        key = str(int(layer))
        layer_counts[key] = layer_counts.get(key, 0) + 1
    return {
        "metric": score_metric,
        "target_domain": ablate_domain,
        "eval_domains": eval_payload,
        "drops": {domain: float(drop) for domain, drop in drops.items()},
        "layer_unit_counts": layer_counts,
        **specificity,
    }


def _eval_domain_payload(baseline: dict, ablated: dict, *, drop: float, score_metric: str) -> dict:
    return {
        "metric": score_metric,
        "baseline_score": float(baseline[score_metric]),
        "ablated_score": float(ablated[score_metric]),
        "drop": float(drop),
        "baseline_accuracy": float(baseline["accuracy"]),
        "ablated_accuracy": float(ablated["accuracy"]),
        "baseline_mean_margin": float(baseline["mean_margin"]),
        "ablated_mean_margin": float(ablated["mean_margin"]),
    }


def _specificity_metrics(drops: dict[str, float], ablate_domain: str, eval_domains: list[str]) -> dict:
    target_drop = float(drops[ablate_domain])
    off_target = [float(drops[domain]) for domain in eval_domains if domain != ablate_domain]
    off_target_mean = float(np.mean(off_target)) if off_target else 0.0
    off_target_max = float(np.max(off_target)) if off_target else 0.0
    return {
        "target_drop": target_drop,
        "off_target_mean_drop": off_target_mean,
        "off_target_max_drop": off_target_max,
        "specificity_ic": target_drop - off_target_mean,
        "specificity_margin_to_max": target_drop - off_target_max,
        "active": bool(target_drop > 0),
        "mean_specific": bool(target_drop > 0 and target_drop > off_target_mean),
        "max_specific": bool(target_drop > 0 and target_drop > off_target_max),
    }


def _random_specificity_summary(
    model,
    tokenizer,
    benchmark_samples: dict[str, list],
    baselines: dict[str, dict],
    analysis_hs: dict[str, np.ndarray],
    units: list[tuple[int, int]],
    *,
    ablate_domain: str,
    width: int,
    n_random: int,
    random_control: str,
    score_metric: str,
    max_length: int,
    batch_size: int,
    choice_normalization: str,
    rng: np.random.RandomState,
) -> dict:
    random_rows = []
    eval_items = (
        {ablate_domain: benchmark_samples[ablate_domain]}.items()
        if random_control == "target"
        else benchmark_samples.items()
    )
    eval_items = list(eval_items)
    for _ in range(n_random):
        random_units = random_layer_units_like(units, width=width, rng=rng, exclude_units=units)
        random_means = mean_values_by_layer_unit(analysis_hs, random_units)
        with LayerUnitMeanAblation(model, random_units, random_means):
            ablated = {
                eval_domain: evaluate_forced_choice_samples(
                    model,
                    tokenizer,
                    eval_domain,
                    samples,
                    max_length=max_length,
                    batch_size=batch_size,
                    normalize=choice_normalization,
                )
                for eval_domain, samples in eval_items
            }
        random_rows.append(
            {
                "drops": {
                    eval_domain: _drop(baselines[eval_domain], ablated[eval_domain], score_metric)
                    for eval_domain, _samples in eval_items
                }
            }
        )

    domains = [domain for domain, _samples in eval_items]
    drop_mean_by_domain = {
        domain: float(np.mean([row["drops"][domain] for row in random_rows]))
        for domain in domains
    }
    target_mean = drop_mean_by_domain.get(ablate_domain)
    return {
        "random_n": n_random,
        "random_control": random_control,
        "random_drop_mean_by_domain": drop_mean_by_domain,
        "random_target_drop_mean": target_mean,
        "random_runs": random_rows,
    }


def _write_specificity_summary_csv(result: dict, path: Path) -> None:
    fieldnames = [
        "method",
        "ablate_domain",
        "k",
        "eval_domain",
        "drop",
        "baseline_score",
        "ablated_score",
        "baseline_accuracy",
        "ablated_accuracy",
        "target_drop",
        "off_target_mean_drop",
        "off_target_max_drop",
        "specificity_ic",
        "specificity_margin_to_max",
        "active",
        "mean_specific",
        "max_specific",
        "random_n",
        "random_control",
        "random_drop_mean",
        "random_target_drop_mean",
        "target_enrichment_over_random",
        "benchmark_n",
        "validation_scope",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for method, method_result in result.get("methods", {}).items():
            for ablate_domain, ablate_result in method_result.get("ablation_domains", {}).items():
                for k, row in ablate_result.get("sweep", {}).items():
                    for eval_domain, eval_row in row.get("eval_domains", {}).items():
                        domain_meta = result.get("domains", {}).get(eval_domain, {})
                        writer.writerow(
                            {
                                "method": method,
                                "ablate_domain": ablate_domain,
                                "k": k,
                                "eval_domain": eval_domain,
                                "drop": eval_row.get("drop"),
                                "baseline_score": eval_row.get("baseline_score"),
                                "ablated_score": eval_row.get("ablated_score"),
                                "baseline_accuracy": eval_row.get("baseline_accuracy"),
                                "ablated_accuracy": eval_row.get("ablated_accuracy"),
                                "target_drop": row.get("target_drop"),
                                "off_target_mean_drop": row.get("off_target_mean_drop"),
                                "off_target_max_drop": row.get("off_target_max_drop"),
                                "specificity_ic": row.get("specificity_ic"),
                                "specificity_margin_to_max": row.get("specificity_margin_to_max"),
                                "active": row.get("active"),
                                "mean_specific": row.get("mean_specific"),
                                "max_specific": row.get("max_specific"),
                                "random_n": row.get("random_n", 0),
                                "random_control": row.get("random_control", "none"),
                                "random_drop_mean": row.get("random_drop_mean_by_domain", {}).get(eval_domain),
                                "random_target_drop_mean": row.get("random_target_drop_mean"),
                                "target_enrichment_over_random": row.get("target_enrichment_over_random"),
                                "benchmark_n": domain_meta.get("benchmark_n"),
                                "validation_scope": domain_meta.get("validation_scope"),
                            }
                        )
