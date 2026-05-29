from __future__ import annotations

import numpy as np

from brainlike_eval.data.loaders import (
    CATEGORIES,
    load_envent_appraisal_localizer,
    load_goemotions_localizer,
    load_language_localizer,
    load_reasoning_localizer,
    load_tom_localizer,
)
from brainlike_eval.evaluation import accepted_answers
from brainlike_eval.phases.localization import is_layer_unit_method


def _drop(baseline: dict, ablated: dict, metric: str) -> float:
    return float(baseline[metric]) - float(ablated[metric])


def _labeled_benchmark_samples(domain: str, samples: list, *, max_eval_samples: int | None) -> list:
    labeled = [sample for sample in samples if accepted_answers(domain, sample)]
    if max_eval_samples is not None:
        labeled = labeled[:max_eval_samples]
    if not labeled:
        raise ValueError(
            f"No labeled benchmark samples found for domain {domain!r}. "
            "Benchmark validation refuses unlabeled or silently substituted data."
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
    localizer_raw = {
        _normalize_text(sample.meta.get("raw_text", ""))
        for sample in localizer_samples
        if sample.meta.get("raw_text")
    }
    benchmark_raw = {
        _normalize_text(sample.meta.get("raw_text", ""))
        for sample in benchmark_samples
        if sample.meta.get("raw_text")
    }
    localizer_sources = {
        str(sample.meta.get("source", ""))
        for sample in localizer_samples
        if sample.meta.get("source")
    }
    benchmark_sources = {
        str(sample.meta.get("source", ""))
        for sample in benchmark_samples
        if sample.meta.get("source")
    }
    localizer_source_files = {
        str(sample.meta.get("source_file", ""))
        for sample in localizer_samples
        if sample.meta.get("source_file")
    }
    benchmark_source_files = {
        str(sample.meta.get("source_file", ""))
        for sample in benchmark_samples
        if sample.meta.get("source_file")
    }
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


def _require_layer_unit_methods(methods: list[str]) -> None:
    bad = [method for method in methods if not is_layer_unit_method(method)]
    if bad:
        raise ValueError(
            "Benchmark validation only supports final all-layer layer-unit localizers. "
            f"Unsupported method(s): {', '.join(bad)}."
        )
