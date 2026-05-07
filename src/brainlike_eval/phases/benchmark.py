from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from brainlike_eval.data.loaders import (
    CATEGORIES,
    load_benchmark_sets,
    load_envent_appraisal_localizer,
    load_goemotions_localizer,
    load_language_localizer,
    load_reasoning_localizer,
    load_tom_localizer,
)
from brainlike_eval.evaluation import accepted_answers, evaluate_forced_choice_samples
from brainlike_eval.io import ensure_dir, save_json
from brainlike_eval.phases.causal import (
    LayerUnitMeanAblation,
    ResidualMeanAblation,
    mean_values_by_layer,
    mean_values_by_layer_unit,
    normalize_layer_units,
    random_layer_units_like,
    rank_dims,
    rank_layer_units,
)
from brainlike_eval.phases.localization import is_layer_unit_method


def run_benchmark_causal_validation(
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
    n_random: int = 5,
    max_length: int = 512,
    batch_size: int = 4,
    choice_normalization: str = "avg_logprob",
    score_metric: str = "mean_margin",
    max_eval_samples: int | None = None,
    seed: int = 42,
    debug: bool = False,
) -> dict:
    """Validate localized units against labeled downstream benchmark behavior.

    Positive validated effects mean ablating the localized substrate hurts the
    domain benchmark more than layer-matched random units. This is the main
    task-relevance endpoint; localizer-contrast loss validation is kept as a
    separate diagnostic.
    """
    domains = domains or ["reasoning", "emotion", "tom"]
    localizer_methods = localizer_methods or ["layer_unit_abs_t", "layer_unit_signed_t", "layer_unit_dim"]
    k_values = k_values or [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
    if n_random < 1:
        raise ValueError("benchmark causal validation requires --n-random >= 1.")
    if score_metric not in {"mean_margin", "accuracy"}:
        raise ValueError(f"Unsupported score metric: {score_metric}")

    n_layers = next(iter(analysis_hs.values())).shape[1]
    width = next(iter(analysis_hs.values())).shape[2]
    k_values = [int(k) for k in k_values if 0 < int(k) <= n_layers * width]
    if not k_values:
        raise ValueError(f"No valid k values for hidden states with {n_layers} layers and width {width}.")

    benchmark_sets = load_benchmark_sets(config, debug=debug, domains=domains)
    localizer_samples = _load_requested_localizers(config, domains, debug=debug)
    out_dir = ensure_dir(output_dir)
    result: dict = {
        "validation": "benchmark_causal",
        "description": (
            "For each domain, select units from the localizer contrast, ablate "
            "them, and measure the drop in labeled benchmark performance relative "
            "to layer-matched random ablations. Positive validated_effect means "
            "the localized units are more task-relevant than random controls."
        ),
        "localizer_methods": localizer_methods,
        "k_values": k_values,
        "n_random": n_random,
        "choice_normalization": choice_normalization,
        "score_metric": score_metric,
        "max_eval_samples": max_eval_samples,
        "seed": seed,
        "domains": {},
    }

    for domain in domains:
        if domain not in CATEGORIES:
            raise ValueError(f"Unsupported domain: {domain}")
        if f"{domain}_target" not in localizer_hs or f"{domain}_control" not in localizer_hs:
            raise KeyError(f"Missing localizer hidden states for domain {domain!r}.")
        samples = _labeled_benchmark_samples(domain, benchmark_sets.get(domain, []), max_eval_samples=max_eval_samples)
        overlap_audit = _overlap_audit(domain, localizer_samples[domain], samples)
        baseline = evaluate_forced_choice_samples(
            model,
            tokenizer,
            domain,
            samples,
            max_length=max_length,
            batch_size=batch_size,
            normalize=choice_normalization,
            keep_examples=20,
        )
        domain_result: dict = {
            "benchmark_n": len(samples),
            "validation_scope": overlap_audit["validation_scope"],
            "overlap_audit": overlap_audit,
            "baseline": baseline,
            "methods": {},
        }
        for method in localizer_methods:
            if is_layer_unit_method(method):
                order, scores = rank_layer_units(localizer_hs, domain, method=method)
                max_k = order.shape[0]
            else:
                order, scores = rank_dims(localizer_hs, domain, layer=config["phase1"]["layer"], method=method)
                max_k = width
            method_result = {
                "score_summary": _score_summary(scores),
                "sweep": {},
            }
            for k in k_values:
                if k > max_k:
                    continue
                rng = np.random.RandomState(seed + 10_000 * _stable_domain_offset(domain) + k)
                if is_layer_unit_method(method):
                    units = normalize_layer_units(order[:k])
                    row = _benchmark_layer_unit_ablation_row(
                        model,
                        tokenizer,
                        domain,
                        samples,
                        analysis_hs,
                        baseline=baseline,
                        units=units,
                        width=width,
                        n_random=n_random,
                        score_metric=score_metric,
                        max_length=max_length,
                        batch_size=batch_size,
                        choice_normalization=choice_normalization,
                        rng=rng,
                    )
                else:
                    dims = order[:k].astype(int).tolist()
                    row = _benchmark_dim_ablation_row(
                        model,
                        tokenizer,
                        domain,
                        samples,
                        analysis_hs,
                        baseline=baseline,
                        dims=dims,
                        width=width,
                        n_random=n_random,
                        score_metric=score_metric,
                        max_length=max_length,
                        batch_size=batch_size,
                        choice_normalization=choice_normalization,
                        rng=rng,
                    )
                row["k"] = k
                method_result["sweep"][str(k)] = row
            domain_result["methods"][method] = method_result
        result["domains"][domain] = domain_result

    save_json(result, out_dir / "benchmark_causal.json")
    _write_summary_csv(result, out_dir / "benchmark_causal_summary.csv")
    return result


def _benchmark_dim_ablation_row(
    model,
    tokenizer,
    domain: str,
    samples: list,
    analysis_hs: dict[str, np.ndarray],
    *,
    baseline: dict,
    dims: list[int],
    width: int,
    n_random: int,
    score_metric: str,
    max_length: int,
    batch_size: int,
    choice_normalization: str,
    rng: np.random.RandomState,
) -> dict:
    means = mean_values_by_layer(analysis_hs, dims)
    with ResidualMeanAblation(model, dims, means):
        specific = evaluate_forced_choice_samples(
            model,
            tokenizer,
            domain,
            samples,
            max_length=max_length,
            batch_size=batch_size,
            normalize=choice_normalization,
        )
    random_runs = []
    random_drops = []
    random_pool = np.asarray([idx for idx in range(width) if idx not in set(dims)], dtype=np.int64)
    if random_pool.size < len(dims):
        random_pool = np.arange(width, dtype=np.int64)
    for _ in range(n_random):
        random_dims = rng.choice(random_pool, len(dims), replace=False).astype(int).tolist()
        random_means = mean_values_by_layer(analysis_hs, random_dims)
        with ResidualMeanAblation(model, random_dims, random_means):
            random_result = evaluate_forced_choice_samples(
                model,
                tokenizer,
                domain,
                samples,
                max_length=max_length,
                batch_size=batch_size,
                normalize=choice_normalization,
            )
        random_runs.append(random_result)
        random_drops.append(_drop(baseline, random_result, score_metric))
    return _benchmark_row_payload(baseline, specific, random_runs, random_drops, score_metric)


def _benchmark_layer_unit_ablation_row(
    model,
    tokenizer,
    domain: str,
    samples: list,
    analysis_hs: dict[str, np.ndarray],
    *,
    baseline: dict,
    units: list[tuple[int, int]],
    width: int,
    n_random: int,
    score_metric: str,
    max_length: int,
    batch_size: int,
    choice_normalization: str,
    rng: np.random.RandomState,
) -> dict:
    means = mean_values_by_layer_unit(analysis_hs, units)
    with LayerUnitMeanAblation(model, units, means):
        specific = evaluate_forced_choice_samples(
            model,
            tokenizer,
            domain,
            samples,
            max_length=max_length,
            batch_size=batch_size,
            normalize=choice_normalization,
        )
    random_runs = []
    random_drops = []
    for _ in range(n_random):
        random_units = random_layer_units_like(units, width=width, rng=rng, exclude_units=units)
        random_means = mean_values_by_layer_unit(analysis_hs, random_units)
        with LayerUnitMeanAblation(model, random_units, random_means):
            random_result = evaluate_forced_choice_samples(
                model,
                tokenizer,
                domain,
                samples,
                max_length=max_length,
                batch_size=batch_size,
                normalize=choice_normalization,
            )
        random_runs.append(random_result)
        random_drops.append(_drop(baseline, random_result, score_metric))
    payload = _benchmark_row_payload(baseline, specific, random_runs, random_drops, score_metric)
    layer_counts: dict[str, int] = {}
    for layer, _dim in units:
        key = str(int(layer))
        layer_counts[key] = layer_counts.get(key, 0) + 1
    payload["layer_unit_counts"] = layer_counts
    return payload


def _benchmark_row_payload(
    baseline: dict,
    specific: dict,
    random_runs: list[dict],
    random_drops: list[float],
    score_metric: str,
) -> dict:
    specific_drop = _drop(baseline, specific, score_metric)
    random_drop_mean = float(np.mean(random_drops))
    random_drop_std = float(np.std(random_drops))
    random_n = len(random_drops)
    random_p_value = float(
        (1 + sum(float(drop) >= specific_drop for drop in random_drops)) / (random_n + 1)
    )
    return {
        "metric": score_metric,
        "baseline_score": float(baseline[score_metric]),
        "specific_score": float(specific[score_metric]),
        "specific_drop": specific_drop,
        "random_drop_mean": random_drop_mean,
        "random_drop_std": random_drop_std,
        "random_n": random_n,
        "random_p_value": random_p_value,
        "validated_effect": specific_drop - random_drop_mean,
        "baseline_accuracy": float(baseline["accuracy"]),
        "specific_accuracy": float(specific["accuracy"]),
        "baseline_mean_margin": float(baseline["mean_margin"]),
        "specific_mean_margin": float(specific["mean_margin"]),
        "random_runs": [
            {
                "accuracy": float(row["accuracy"]),
                "mean_margin": float(row["mean_margin"]),
                "drop": float(drop),
            }
            for row, drop in zip(random_runs, random_drops)
        ],
    }


def _drop(baseline: dict, ablated: dict, metric: str) -> float:
    return float(baseline[metric]) - float(ablated[metric])


def _labeled_benchmark_samples(domain: str, samples: list, *, max_eval_samples: int | None) -> list:
    labeled = [sample for sample in samples if accepted_answers(domain, sample)]
    if max_eval_samples is not None:
        labeled = labeled[:max_eval_samples]
    if not labeled:
        raise ValueError(
            f"No labeled benchmark samples found for domain {domain!r}. "
            "Benchmark causal validation refuses unlabeled or silently substituted data."
        )
    return labeled


def _load_requested_localizers(
    config: dict,
    domains: list[str],
    *,
    debug: bool,
) -> dict[str, tuple[list, list]]:
    n = config["data"]["debug_samples"] if debug else config["data"]["samples_per_category"]
    prompts = config["prompts"]
    seed = config["data"]["seed"]
    out: dict[str, tuple[list, list]] = {}
    for domain in domains:
        if domain == "language":
            out[domain] = load_language_localizer(config["data"]["language"]["stimuli_dir"], prompts["language"])
        elif domain == "reasoning":
            out[domain] = load_reasoning_localizer(min(n, 100), seed)
        elif domain == "emotion":
            mode = config["data"]["emotion"].get("localizer", "envent_appraisal")
            if mode == "envent_appraisal":
                out[domain] = load_envent_appraisal_localizer(config, prompts["emotion"], n, seed)
            elif mode == "goemotions":
                out[domain] = load_goemotions_localizer(prompts["emotion"], n, seed)
            else:
                raise ValueError(f"Unsupported emotion localizer: {mode}")
        elif domain == "tom":
            out[domain] = load_tom_localizer(config["data"]["tom"]["bigtom_dir"], n, seed)
        else:
            raise ValueError(f"Unsupported domain: {domain}")
    return out


def _overlap_audit(domain: str, localizer_pair: tuple[list, list], benchmark_samples: list) -> dict:
    localizer_samples = list(localizer_pair[0]) + list(localizer_pair[1])
    localizer_prompts = {_normalize_text(sample.text) for sample in localizer_samples}
    benchmark_prompts = {_normalize_text(sample.text) for sample in benchmark_samples}
    localizer_raw = {_normalize_text(sample.meta.get("raw_text", "")) for sample in localizer_samples if sample.meta.get("raw_text")}
    benchmark_raw = {_normalize_text(sample.meta.get("raw_text", "")) for sample in benchmark_samples if sample.meta.get("raw_text")}
    localizer_sources = {str(sample.meta.get("source", "")) for sample in localizer_samples if sample.meta.get("source")}
    benchmark_sources = {str(sample.meta.get("source", "")) for sample in benchmark_samples if sample.meta.get("source")}
    localizer_source_files = {str(sample.meta.get("source_file", "")) for sample in localizer_samples if sample.meta.get("source_file")}
    benchmark_source_files = {str(sample.meta.get("source_file", "")) for sample in benchmark_samples if sample.meta.get("source_file")}
    localizer_semantic = {_semantic_key(sample) for sample in localizer_samples}
    benchmark_semantic = {_semantic_key(sample) for sample in benchmark_samples}
    localizer_semantic.discard(())
    benchmark_semantic.discard(())

    exact_prompt_overlap = len(localizer_prompts & benchmark_prompts)
    raw_text_overlap = len(localizer_raw & benchmark_raw)
    source_file_overlap = len(localizer_source_files & benchmark_source_files)
    semantic_key_overlap = len(localizer_semantic & benchmark_semantic)
    scope = _validation_scope(
        domain,
        exact_prompt_overlap=exact_prompt_overlap,
        raw_text_overlap=raw_text_overlap,
        source_file_overlap=source_file_overlap,
        semantic_key_overlap=semantic_key_overlap,
        benchmark_sources=benchmark_sources,
    )
    return {
        "validation_scope": scope,
        "localizer_n": len(localizer_samples),
        "benchmark_n": len(benchmark_samples),
        "exact_prompt_overlap": exact_prompt_overlap,
        "raw_text_overlap": raw_text_overlap,
        "source_file_overlap": source_file_overlap,
        "semantic_key_overlap": semantic_key_overlap,
        "localizer_sources": sorted(localizer_sources),
        "benchmark_sources": sorted(benchmark_sources),
        "localizer_source_files": sorted(localizer_source_files),
        "benchmark_source_files": sorted(benchmark_source_files),
    }


def _semantic_key(sample) -> tuple:
    meta = sample.meta
    if meta.get("source_file") and meta.get("text_id") and meta.get("round_number"):
        return ("envent", str(meta.get("source_file")), str(meta.get("round_number")), str(meta.get("text_id")))
    if meta.get("id"):
        return ("id", str(meta.get("source")), str(meta.get("id")))
    if meta.get("condition") and meta.get("question") and meta.get("answer"):
        return (
            "condition_qa",
            str(meta.get("condition")),
            _normalize_text(meta.get("question", "")),
            _normalize_text(meta.get("answer", "")),
        )
    if meta.get("question") and meta.get("answer"):
        return ("qa", _normalize_text(meta.get("question", "")), _normalize_text(meta.get("answer", "")))
    return ()


def _validation_scope(
    domain: str,
    *,
    exact_prompt_overlap: int,
    raw_text_overlap: int,
    source_file_overlap: int,
    semantic_key_overlap: int,
    benchmark_sources: set[str] | None = None,
) -> str:
    if exact_prompt_overlap > 0:
        return "exact_prompt_overlap_warning"
    if domain == "language":
        return "external_benchmark"
    if domain == "reasoning":
        return "external_benchmark" if semantic_key_overlap == 0 else "semantic_overlap_warning"
    if domain == "emotion":
        if raw_text_overlap > 0 or source_file_overlap > 0 or semantic_key_overlap > 0:
            return "same_source_item_overlap_warning"
        return "within_family_heldout_file"
    if domain == "tom":
        external_sources = {"exploretom", "exploretom_mc", "social_iqa"}
        if any(source in external_sources for source in (benchmark_sources or set())):
            if raw_text_overlap > 0 or source_file_overlap > 0 or semantic_key_overlap > 0:
                return "tom_external_overlap_warning"
            return "external_tom_benchmark"
        return "within_family_possible_item_overlap" if semantic_key_overlap > 0 else "within_family_benchmark"
    return "benchmark"


def _normalize_text(value: object) -> str:
    return " ".join(str(value).lower().split())


def _score_summary(scores: np.ndarray) -> dict:
    arr = np.asarray(scores, dtype=np.float64)
    return {
        "min": float(np.nanmin(arr)),
        "max": float(np.nanmax(arr)),
        "mean": float(np.nanmean(arr)),
        "std": float(np.nanstd(arr)),
    }


def _stable_domain_offset(domain: str) -> int:
    return {name: idx + 1 for idx, name in enumerate(CATEGORIES)}[domain]


def _write_summary_csv(result: dict, path: Path) -> None:
    fieldnames = [
        "domain",
        "method",
        "k",
        "metric",
        "baseline_score",
        "specific_score",
        "specific_drop",
        "random_drop_mean",
        "random_drop_std",
        "random_n",
        "random_p_value",
        "validated_effect",
        "baseline_accuracy",
        "specific_accuracy",
        "baseline_mean_margin",
        "specific_mean_margin",
        "benchmark_n",
        "validation_scope",
        "exact_prompt_overlap",
        "raw_text_overlap",
        "source_file_overlap",
        "semantic_key_overlap",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for domain, domain_result in result.get("domains", {}).items():
            benchmark_n = domain_result.get("benchmark_n")
            audit = domain_result.get("overlap_audit", {})
            for method, method_result in domain_result.get("methods", {}).items():
                for k, row in method_result.get("sweep", {}).items():
                    writer.writerow(
                        {
                            "domain": domain,
                            "method": method,
                            "k": k,
                            "metric": row.get("metric"),
                            "baseline_score": row.get("baseline_score"),
                            "specific_score": row.get("specific_score"),
                            "specific_drop": row.get("specific_drop"),
                            "random_drop_mean": row.get("random_drop_mean"),
                            "random_drop_std": row.get("random_drop_std"),
                            "random_n": row.get("random_n"),
                            "random_p_value": row.get("random_p_value"),
                            "validated_effect": row.get("validated_effect"),
                            "baseline_accuracy": row.get("baseline_accuracy"),
                            "specific_accuracy": row.get("specific_accuracy"),
                            "baseline_mean_margin": row.get("baseline_mean_margin"),
                            "specific_mean_margin": row.get("specific_mean_margin"),
                            "benchmark_n": benchmark_n,
                            "validation_scope": domain_result.get("validation_scope"),
                            "exact_prompt_overlap": audit.get("exact_prompt_overlap"),
                            "raw_text_overlap": audit.get("raw_text_overlap"),
                            "source_file_overlap": audit.get("source_file_overlap"),
                            "semantic_key_overlap": audit.get("semantic_key_overlap"),
                        }
                    )
