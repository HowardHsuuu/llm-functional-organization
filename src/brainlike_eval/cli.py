from __future__ import annotations

import argparse
import csv
import logging
import random
import re
from pathlib import Path

import numpy as np

from brainlike_eval.config import load_config, output_dirs, phase_list, run_tag
from brainlike_eval.data.loaders import EKMAN, ENVENT_EMOTIONS, load_analysis_sets, load_localizers
from brainlike_eval.evaluation import choice_log_likelihoods, texts_from_config
from brainlike_eval.io import ensure_dir, load_json, save_json
from brainlike_eval.models.hidden_states import load_model_and_tokenizer
from brainlike_eval.phases.causal import run_causal_suite
from brainlike_eval.phases.contrastive import run_contrastive_causal_validation
from brainlike_eval.phases.directions import run_directional_localization
from brainlike_eval.phases.dissociation import extract_cross_task_matrix
from brainlike_eval.phases.localization import CATEGORIES, run_localization
from brainlike_eval.phases.robustness import (
    cka_permutation_test,
    downsample_scale3,
    iou_chance_baseline,
    metric_comparison,
    scale3_sensitivity,
    split_half_cka,
    topk_sensitivity,
)
from brainlike_eval.phases.substrates import build_validated_substrates, run_validated_geometry, save_validated_geometry
from brainlike_eval.pipeline import run_pipeline
from brainlike_eval.pipeline import load_analysis_arrays, load_localizer_arrays
from brainlike_eval.plotting.paper import generate_aggregate_figures, generate_standard_figures
from brainlike_eval.extensions.components import COMPONENTS, run_component_suite
from brainlike_eval.summary import format_summary, summarize_run


def run_command(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    if args.outputs_dir:
        config["paths"]["outputs_dir"] = args.outputs_dir
    if args.emotion_localizer:
        config["data"]["emotion"]["localizer"] = args.emotion_localizer
    if args.pooling:
        config["model"]["pooling"] = args.pooling
    run_pipeline(
        config,
        phases=phase_list(args.phases),
        debug=args.debug,
        skip_extraction=args.skip_extraction,
        random_init=args.random_init,
        phase4_localizer_methods=_csv(args.phase4_localizers) if args.phase4_localizers else None,
    )


def plot_command(args: argparse.Namespace) -> None:
    written = generate_standard_figures(
        args.results_dir,
        args.figures_dir,
        random_results_dir=args.random_results_dir,
        hidden_states_dir=args.hidden_states_dir,
        random_hidden_states_dir=args.random_hidden_states_dir,
        max_tsne_per_domain=args.max_tsne_per_domain,
        formats=tuple(args.formats.split(",")),
    )
    for path in written:
        logging.info("wrote %s", path)


def plot_aggregate_command(args: argparse.Namespace) -> None:
    written = generate_aggregate_figures(
        args.results_root,
        args.figures_dir,
        pattern=args.pattern,
        model_prefix=args.model_prefix,
        require_dim=args.require_dim,
        p_threshold=args.p_threshold,
        formats=tuple(args.formats.split(",")),
    )
    for path in written:
        logging.info("wrote %s", path)


def causal_command(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    if args.outputs_dir:
        config["paths"]["outputs_dir"] = args.outputs_dir
    tag = args.run_tag or run_tag(config, debug=args.debug, random_init=args.random_init)
    dirs = output_dirs(config, tag)
    hidden_dir = Path(args.hidden_states_dir) if args.hidden_states_dir else dirs["hidden_states"]
    results_dir = Path(args.results_dir) if args.results_dir else dirs["results"]
    localizer_hs = load_localizer_arrays(hidden_dir)
    analysis_hs = load_analysis_arrays(hidden_dir)
    phase1_path = results_dir / "phase1_localization.json"
    if not phase1_path.exists():
        raise FileNotFoundError(f"Missing phase1 localization file: {phase1_path}")
    phase1 = load_json(phase1_path)
    model, tokenizer = load_model_and_tokenizer(
        config["model"]["name"],
        dtype=config["model"]["dtype"],
        random_init=args.random_init,
        output_hidden_states=False,
    )
    phase4_cfg = config.get("phase4", {})
    eval_texts = texts_from_config(
        config,
        debug=args.debug,
        max_per_domain=args.max_eval_samples or phase4_cfg.get("max_eval_samples", 100),
    )
    experiments = _csv(args.experiments) or phase4_cfg.get("experiments", ["ablation", "steering"])
    methods = _csv(args.localizer_methods) if args.localizer_methods else phase4_cfg.get("localizer_methods", ["t_test"])
    for method in methods:
        key = _phase1_key_for_method(method)
        if key not in phase1:
            raise KeyError(f"Missing {key} in {phase1_path}")
        out_dir = results_dir / ("causal_validation" if method == "t_test" else f"causal_validation_{method}")
        run_causal_suite(
            model,
            tokenizer,
            localizer_hs,
            analysis_hs,
            phase1[key],
            eval_texts,
            out_dir,
            experiments=_experiments_for_localizer(experiments, method),
            k_values=[int(x) for x in _csv(args.k_values)] if args.k_values else phase4_cfg.get("k_values", [10, 20, 50, 100, 200]),
            n_random=args.n_random if args.n_random is not None else phase4_cfg.get("n_random", 5),
            max_length=config["model"]["max_seq_length"],
            batch_size=args.batch_size or phase4_cfg.get("batch_size", config["model"]["batch_size"]),
            top_k_percent=config["phase1"]["top_k_percent"],
            alphas=[float(x) for x in _csv(args.alphas)] if args.alphas else phase4_cfg.get("alphas", [-2, -1, 0, 1, 2]),
            seed=config["data"]["seed"],
            localizer_method=method,
        )
    validated = build_validated_substrates(results_dir, methods=tuple(methods), write=True)
    geometry = run_validated_geometry(analysis_hs, validated, layer=config.get("phase2", {}).get("layer", -1))
    if geometry:
        save_validated_geometry(geometry, results_dir)


def null_localizer_command(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    if args.outputs_dir:
        config["paths"]["outputs_dir"] = args.outputs_dir
    hidden_dir = Path(args.hidden_states_dir)
    source_results_dir = Path(args.results_dir)
    control_type = args.control_type.replace("-", "_")
    control_dir = (
        Path(args.control_dir)
        if args.control_dir
        else source_results_dir.parent / f"{source_results_dir.name}__{control_type}"
    )
    control_dir = ensure_dir(control_dir)

    localizer_hs = load_localizer_arrays(hidden_dir)
    analysis_hs = load_analysis_arrays(hidden_dir)
    _require_localizer_arrays(localizer_hs, context=f"hidden states at {hidden_dir}")
    if control_type == "shuffled_labels":
        control_hs = _shuffle_localizer_labels(localizer_hs, seed=args.seed)
        description = "Target/control rows are permuted within each domain while preserving original sample counts."
        mapping = None
    elif control_type == "domain_swap":
        mapping = _parse_domain_map(args.domain_map)
        control_hs = _domain_swap_localizer(localizer_hs, mapping=mapping)
        description = "Each domain is localized with target/control arrays from a different source domain."
    else:
        raise ValueError(f"Unsupported control type: {args.control_type}")
    phase1 = run_localization(
        control_hs,
        layer=config["phase1"]["layer"],
        top_k_percent=config["phase1"]["top_k_percent"],
    )
    phase1["control"] = {
        "type": control_type,
        "description": description,
        "seed": args.seed,
        "domain_map": mapping,
        "source_results_dir": str(source_results_dir),
        "source_hidden_states_dir": str(hidden_dir),
    }
    save_json(phase1, control_dir / "phase1_localization.json")
    save_json(phase1["control"], control_dir / "control_manifest.json")

    model, tokenizer = load_model_and_tokenizer(
        config["model"]["name"],
        dtype=config["model"]["dtype"],
        random_init=args.random_init,
        output_hidden_states=False,
    )
    phase4_cfg = config.get("phase4", {})
    eval_texts = texts_from_config(
        config,
        debug=args.debug,
        max_per_domain=args.max_eval_samples or phase4_cfg.get("max_eval_samples", 100),
    )
    experiments = _csv(args.experiments) or ["ablation"]
    methods = _csv(args.localizer_methods) if args.localizer_methods else phase4_cfg.get("localizer_methods", ["t_test", "dim"])
    _validate_localizer_methods(methods)
    for method in methods:
        key = _phase1_key_for_method(method)
        if key not in phase1:
            raise KeyError(f"Missing {key} in {control_type} localizer output")
        out_dir = control_dir / ("causal_validation" if method == "t_test" else f"causal_validation_{method}")
        run_causal_suite(
            model,
            tokenizer,
            control_hs,
            analysis_hs,
            phase1[key],
            eval_texts,
            out_dir,
            experiments=_experiments_for_localizer(experiments, method),
            k_values=[int(x) for x in _csv(args.k_values)] if args.k_values else phase4_cfg.get("k_values", [10, 20, 50, 100, 200]),
            n_random=args.n_random if args.n_random is not None else phase4_cfg.get("n_random", 5),
            max_length=config["model"]["max_seq_length"],
            batch_size=args.batch_size or phase4_cfg.get("batch_size", config["model"]["batch_size"]),
            top_k_percent=config["phase1"]["top_k_percent"],
            alphas=[float(x) for x in _csv(args.alphas)] if args.alphas else phase4_cfg.get("alphas", [-2, -1, 0, 1, 2]),
            seed=args.seed,
            localizer_method=method,
        )
    validated = build_validated_substrates(control_dir, methods=tuple(methods), write=True)
    geometry = run_validated_geometry(analysis_hs, validated, layer=config.get("phase2", {}).get("layer", -1))
    if geometry:
        save_validated_geometry(geometry, control_dir)
    save_json(summarize_run(control_dir), control_dir / "summary.json")
    logging.info("wrote %s control to %s", control_type, control_dir)


def heldout_k_command(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    if args.outputs_dir:
        config["paths"]["outputs_dir"] = args.outputs_dir
    hidden_dir = Path(args.hidden_states_dir)
    results_dir = Path(args.results_dir)
    out_root = ensure_dir(Path(args.control_dir) if args.control_dir else results_dir / "heldout_k")
    localizer_hs = load_localizer_arrays(hidden_dir)
    analysis_hs = load_analysis_arrays(hidden_dir)
    phase1_path = results_dir / "phase1_localization.json"
    if not phase1_path.exists():
        raise FileNotFoundError(f"Missing phase1 localization file: {phase1_path}")
    phase1 = load_json(phase1_path)
    select_texts, heldout_texts, split_manifest = _split_eval_texts_from_config(
        config,
        debug=args.debug,
        max_per_domain=args.max_eval_samples or config.get("phase4", {}).get("max_eval_samples", 100),
        heldout_fraction=args.heldout_fraction,
        seed=args.seed,
    )
    save_json(split_manifest, out_root / "split_manifest.json")

    model, tokenizer = load_model_and_tokenizer(
        config["model"]["name"],
        dtype=config["model"]["dtype"],
        random_init=args.random_init,
        output_hidden_states=False,
    )
    phase4_cfg = config.get("phase4", {})
    methods = _csv(args.localizer_methods) if args.localizer_methods else phase4_cfg.get("localizer_methods", ["t_test", "dim"])
    _validate_localizer_methods(methods)
    k_values = [int(x) for x in _csv(args.k_values)] if args.k_values else phase4_cfg.get("k_values", [10, 20, 50, 100, 200])
    summaries = {"control": "heldout_k_star", "methods": {}, "split": split_manifest}
    for method in methods:
        key = _phase1_key_for_method(method)
        if key not in phase1:
            raise KeyError(f"Missing {key} in {phase1_path}")
        method_root = ensure_dir(out_root / method)
        select_dir = method_root / "selection"
        heldout_dir = method_root / "heldout"
        run_causal_suite(
            model,
            tokenizer,
            localizer_hs,
            analysis_hs,
            phase1[key],
            select_texts,
            select_dir,
            experiments=["ablation"],
            k_values=k_values,
            n_random=args.n_random if args.n_random is not None else phase4_cfg.get("n_random", 5),
            max_length=config["model"]["max_seq_length"],
            batch_size=args.batch_size or phase4_cfg.get("batch_size", config["model"]["batch_size"]),
            top_k_percent=config["phase1"]["top_k_percent"],
            alphas=phase4_cfg.get("alphas", [-2, -1, 0, 1, 2]),
            seed=args.seed,
            localizer_method=method,
        )
        run_causal_suite(
            model,
            tokenizer,
            localizer_hs,
            analysis_hs,
            phase1[key],
            heldout_texts,
            heldout_dir,
            experiments=["ablation"],
            k_values=k_values,
            n_random=args.n_random if args.n_random is not None else phase4_cfg.get("n_random", 5),
            max_length=config["model"]["max_seq_length"],
            batch_size=args.batch_size or phase4_cfg.get("batch_size", config["model"]["batch_size"]),
            top_k_percent=config["phase1"]["top_k_percent"],
            alphas=phase4_cfg.get("alphas", [-2, -1, 0, 1, 2]),
            seed=args.seed + 1,
            localizer_method=method,
        )
        select_exp = load_json(select_dir / "exp1_sweep.json")
        heldout_exp = load_json(heldout_dir / "exp1_sweep.json")
        heldout_summary = _summarize_heldout_k(select_exp, heldout_exp)
        save_json(heldout_summary, method_root / "heldout_k_summary.json")
        _write_heldout_k_csv(heldout_summary, method_root / "heldout_k_summary.csv")
        summaries["methods"][method] = heldout_summary
    save_json(summaries, out_root / "heldout_k_summary.json")
    logging.info("wrote held-out k* validation to %s", out_root)


def contrastive_causal_command(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    if args.outputs_dir:
        config["paths"]["outputs_dir"] = args.outputs_dir
    hidden_dir = Path(args.hidden_states_dir)
    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir) if args.output_dir else results_dir / "contrastive_validation"
    localizer_hs = load_localizer_arrays(hidden_dir)
    analysis_hs = load_analysis_arrays(hidden_dir)
    _require_localizer_arrays(localizer_hs, context=f"hidden states at {hidden_dir}")
    if not analysis_hs:
        raise KeyError(f"Missing analysis arrays in hidden states at {hidden_dir}")

    methods = _csv(args.localizer_methods) if args.localizer_methods else [
        "layer_unit_abs_t",
        "layer_unit_signed_t",
        "layer_unit_dim",
    ]
    _validate_localizer_methods(methods)
    domains = _csv(args.domains) if args.domains else CATEGORIES
    _validate_domains(domains)
    model, tokenizer = load_model_and_tokenizer(
        config["model"]["name"],
        dtype=config["model"]["dtype"],
        random_init=args.random_init,
        output_hidden_states=False,
    )
    phase4_cfg = config.get("phase4", {})
    result = run_contrastive_causal_validation(
        model,
        tokenizer,
        config,
        localizer_hs,
        analysis_hs,
        output_dir,
        domains=domains,
        localizer_methods=methods,
        k_values=[int(x) for x in _csv(args.k_values)] if args.k_values else phase4_cfg.get("k_values", [10, 20, 50, 100, 200]),
        n_random=args.n_random if args.n_random is not None else phase4_cfg.get("n_random", 5),
        max_length=args.max_length or config["model"]["max_seq_length"],
        batch_size=args.batch_size or phase4_cfg.get("batch_size", config["model"]["batch_size"]),
        heldout_fraction=args.heldout_fraction,
        max_eval_samples=args.max_eval_samples,
        seed=args.seed,
        debug=args.debug,
    )
    logging.info("wrote contrastive causal validation to %s", output_dir)
    logging.info("contrastive validation domains: %s", ", ".join(result.get("domains", {}).keys()))


def competence_command(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    if args.outputs_dir:
        config["paths"]["outputs_dir"] = args.outputs_dir
    scoring = args.scoring.replace("-", "_")
    model, tokenizer = load_model_and_tokenizer(
        config["model"]["name"],
        dtype=config["model"]["dtype"],
        random_init=args.random_init,
        output_hidden_states=False,
    )
    analysis_sets = load_analysis_sets(config, debug=args.debug)
    domains = _csv(args.domains) or CATEGORIES
    _validate_domains(domains)
    out = {
        "model": config["model"]["name"],
        "scoring": scoring,
        "choice_normalization": args.choice_normalization if scoring == "forced_choice" else None,
        "domains": {},
        "note": (
            "Competence is evaluated with forced-choice conditional likelihood by default, "
            "which is appropriate for base and instruct models. Generation scoring is available "
            "only as an explicit diagnostic. Language has no discrete answer in this benchmark "
            "and is reported as not_applicable when requested."
        ),
    }
    for domain in domains:
        samples = analysis_sets.get(domain, [])
        if not samples:
            raise ValueError(f"No analysis samples found for requested competence domain {domain!r}")
        labeled = [sample for sample in samples if _accepted_answers(domain, sample)]
        labeled = labeled[: args.max_samples]
        if not labeled:
            if domain != "language":
                raise ValueError(
                    f"No labeled samples found for requested competence domain {domain!r}; "
                    "refusing to write a silent not_applicable result."
                )
            out["domains"][domain] = {
                "n": 0,
                "accuracy": None,
                "status": "not_applicable_or_unlabeled",
            }
            continue
        if scoring == "forced_choice":
            domain_result = _forced_choice_competence(
                model,
                tokenizer,
                domain,
                labeled,
                max_length=args.max_length or config["model"]["max_seq_length"],
                batch_size=args.batch_size or config["model"]["batch_size"],
                choice_normalization=args.choice_normalization,
                keep_examples=args.keep_examples,
            )
        elif scoring == "generation":
            domain_result = _generation_competence(
                model,
                tokenizer,
                domain,
                labeled,
                batch_size=args.batch_size or config["model"]["batch_size"],
                max_length=args.max_length or config["model"]["max_seq_length"],
                max_new_tokens=args.max_new_tokens,
                keep_examples=args.keep_examples,
            )
        else:
            raise ValueError(f"Unsupported competence scoring mode: {args.scoring}")
        out["domains"][domain] = domain_result
    output = Path(args.output)
    save_json(out, output)
    _write_competence_csv(out, output.with_suffix(".csv"))
    logging.info("wrote behavioral competence to %s", output)


def _forced_choice_competence(
    model,
    tokenizer,
    domain: str,
    samples: list,
    *,
    max_length: int,
    batch_size: int,
    choice_normalization: str,
    keep_examples: int,
) -> dict:
    candidate_sets = [_choice_candidates(domain, sample, samples) for sample in samples]
    prompts_and_choices = [
        (sample.text, [candidate["score_text"] for candidate in candidates])
        for sample, candidates in zip(samples, candidate_sets)
    ]
    scored_sets = choice_log_likelihoods(
        model,
        tokenizer,
        prompts_and_choices,
        max_length=max_length,
        batch_size=batch_size,
        normalize=choice_normalization,
    )
    rows = []
    correct = 0
    for sample, candidates, scored in zip(samples, candidate_sets, scored_sets):
        scored_by_index = {int(row["choice_index"]): row for row in scored}
        merged = []
        for idx, candidate in enumerate(candidates):
            score = scored_by_index[idx]
            merged.append(
                {
                    "label": candidate["label"],
                    "text": candidate["text"],
                    "score_text": candidate["score_text"],
                    "correct_candidate": candidate["correct"],
                    "score": score["score"],
                    "sum_logprob": score["sum_logprob"],
                    "avg_logprob": score["avg_logprob"],
                    "token_count": score["token_count"],
                }
            )
        prediction = max(merged, key=lambda row: float(row["score"]))
        hit = bool(prediction["correct_candidate"])
        correct += int(hit)
        rows.append(
            {
                "prompt": sample.text,
                "prediction": prediction["label"],
                "prediction_text": prediction["text"],
                "accepted_answers": _accepted_answers(domain, sample),
                "correct": hit,
                "candidates": merged,
                "meta": sample.meta,
            }
        )
    return {
        "n": len(rows),
        "accuracy": float(correct / max(1, len(rows))),
        "correct": correct,
        "scoring": "forced_choice",
        "choice_normalization": choice_normalization,
        "examples": rows[:keep_examples],
    }


def _generation_competence(
    model,
    tokenizer,
    domain: str,
    samples: list,
    *,
    batch_size: int,
    max_length: int,
    max_new_tokens: int,
    keep_examples: int,
) -> dict:
    prompts = [sample.text for sample in samples]
    continuations = _generate_continuations(
        model,
        tokenizer,
        prompts,
        max_new_tokens=max_new_tokens,
        max_length=max_length,
        batch_size=batch_size,
    )
    rows = []
    correct = 0
    for sample, continuation in zip(samples, continuations):
        accepted = _accepted_answers(domain, sample)
        prediction = _parse_prediction(domain, continuation, sample)
        hit = _prediction_matches(prediction, accepted)
        correct += int(hit)
        rows.append(
            {
                "prompt": sample.text,
                "prediction": prediction,
                "raw_completion": continuation,
                "accepted_answers": accepted,
                "correct": hit,
                "meta": sample.meta,
            }
        )
    return {
        "n": len(rows),
        "accuracy": float(correct / max(1, len(rows))),
        "correct": correct,
        "scoring": "generation_exact_match",
        "examples": rows[:keep_examples],
    }


def directions_command(args: argparse.Namespace) -> None:
    localizer_hs = load_localizer_arrays(args.hidden_states_dir)
    result = run_directional_localization(
        localizer_hs,
        layer=args.layer,
        k_percent=args.top_k_percent,
        methods=tuple(_csv(args.methods)),
    )
    results_dir = Path(args.results_dir)
    save_json(result, results_dir / "directional_localization.json")
    _save_direction_arrays(result, results_dir / "directional_localization.npz")


def substrates_command(args: argparse.Namespace) -> None:
    results_dir = Path(args.results_dir)
    validated = build_validated_substrates(
        results_dir,
        methods=tuple(_csv(args.methods)),
        write=True,
    )
    logging.info("wrote %s", results_dir / "validated_substrates.json")
    if args.hidden_states_dir:
        analysis_hs = load_analysis_arrays(Path(args.hidden_states_dir))
        geometry = run_validated_geometry(analysis_hs, validated, layer=args.layer)
        save_validated_geometry(geometry, results_dir)
        logging.info("wrote validated geometry under %s", results_dir / "validated_geometry")


def robustness_command(args: argparse.Namespace) -> None:
    localizer_hs = load_localizer_arrays(args.hidden_states_dir)
    analysis_hs = load_analysis_arrays(args.hidden_states_dir)
    results_dir = Path(args.results_dir)
    out_dir = results_dir / "robustness"
    out_dir.mkdir(parents=True, exist_ok=True)
    experiments = set(_csv(args.experiments) or ["split_half", "permutation", "iou", "topk", "scale3", "downsample", "metrics"])
    phase1_path = results_dir / "phase1_localization.json"
    neuron_sets = load_json(phase1_path)["neuron_sets"] if phase1_path.exists() else {}
    if "split_half" in experiments:
        save_json(split_half_cka(analysis_hs), out_dir / "split_half_cka.json")
    if "permutation" in experiments:
        save_json(
            cka_permutation_test(analysis_hs, n_permutations=args.n_permutations),
            out_dir / "cka_permutation_test.json",
        )
    if "iou" in experiments:
        width = next(iter(analysis_hs.values())).shape[2] if analysis_hs else args.hidden_size
        save_json(iou_chance_baseline(width, args.top_k_percent), out_dir / "iou_chance_baseline.json")
    if "topk" in experiments and localizer_hs and analysis_hs:
        save_json(
            topk_sensitivity(localizer_hs, analysis_hs, top_k_percents=[float(x) for x in _csv(args.topk_grid)]),
            out_dir / "topk_sensitivity.json",
        )
    if "scale3" in experiments and analysis_hs and neuron_sets:
        save_json(scale3_sensitivity(analysis_hs, neuron_sets), out_dir / "scale3_sensitivity.json")
    if "downsample" in experiments and analysis_hs and neuron_sets:
        save_json(downsample_scale3(analysis_hs, neuron_sets, n_per_domain=args.downsample_n), out_dir / "downsample_scale3.json")
    if "metrics" in experiments and analysis_hs:
        save_json(metric_comparison(analysis_hs), out_dir / "metric_comparison.json")


def components_command(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    if args.outputs_dir:
        config["paths"]["outputs_dir"] = args.outputs_dir
    model, tokenizer = load_model_and_tokenizer(
        config["model"]["name"],
        dtype=config["model"]["dtype"],
        random_init=args.random_init,
        output_hidden_states=False,
    )
    localizers = load_localizers(config, debug=args.debug)
    analysis_sets = load_analysis_sets(config, debug=args.debug)
    localizer_texts = {
        domain: {
            "target": [sample.text for sample in target],
            "control": [sample.text for sample in control],
        }
        for domain, (target, control) in localizers.items()
    }
    eval_texts = {
        domain: [sample.text for sample in samples[:args.max_eval_samples]]
        for domain, samples in analysis_sets.items()
    }
    tag = run_tag(config, debug=args.debug, random_init=args.random_init)
    default_out = output_dirs(config, tag)["results"] / "component_localization"
    run_component_suite(
        model,
        tokenizer,
        localizer_texts,
        eval_texts,
        args.results_dir or default_out,
        components=_csv(args.components) or COMPONENTS,
        k_percents=[float(x) for x in _csv(args.k_percents)],
        n_random=args.n_random,
        batch_size=args.batch_size or config["model"]["batch_size"],
        max_seq_length=config["model"]["max_seq_length"],
        run_ablation=not args.skip_ablation,
    )


def summarize_command(args: argparse.Namespace) -> None:
    summary = summarize_run(args.results_dir)
    if args.json:
        save_json(summary, args.json)
    print(format_summary(summary))


def _csv(value: str | None) -> list[str]:
    if not value:
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def _save_direction_arrays(result: dict, path: Path) -> None:
    arrays = {}
    layer = int(result.get("layer", -1))
    for domain, payload in result.get("domains", {}).items():
        dim = payload.get("dim_select", {}).get("neuron_set")
        if dim is not None:
            arrays[f"{domain}__dim_select__layer{layer}"] = np.asarray(dim, dtype=np.int32)
        for method in ("mean_diff", "leace"):
            directions = payload.get(method, {}).get("directions", {})
            for layer_key, vector in directions.items():
                arrays[f"{domain}__{method}__layer{layer_key}"] = np.asarray(vector, dtype=np.float32)
    if arrays:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)


def _shuffle_localizer_labels(localizer_hs: dict[str, np.ndarray], *, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.RandomState(seed)
    shuffled: dict[str, np.ndarray] = {}
    for domain in CATEGORIES:
        target_key = f"{domain}_target"
        control_key = f"{domain}_control"
        target = localizer_hs.get(target_key)
        control = localizer_hs.get(control_key)
        if target is None or control is None:
            missing = [key for key, value in ((target_key, target), (control_key, control)) if value is None]
            raise KeyError(f"Missing localizer arrays for shuffled-label control: {', '.join(missing)}")
        if target.shape[0] == 0 or control.shape[0] == 0:
            raise ValueError(
                f"Cannot shuffle empty target/control arrays for {domain}: "
                f"target_n={target.shape[0]}, control_n={control.shape[0]}"
            )
        combined = np.concatenate([target, control], axis=0)
        order = rng.permutation(combined.shape[0])
        n_target = target.shape[0]
        shuffled[target_key] = combined[order[:n_target]]
        shuffled[control_key] = combined[order[n_target:]]
    return shuffled


def _domain_swap_localizer(localizer_hs: dict[str, np.ndarray], *, mapping: dict[str, str] | None = None) -> dict[str, np.ndarray]:
    default = {
        "language": "reasoning",
        "reasoning": "emotion",
        "emotion": "tom",
        "tom": "language",
    }
    mapping = mapping or default
    swapped: dict[str, np.ndarray] = {}
    for target_domain in CATEGORIES:
        source_domain = mapping.get(target_domain, default[target_domain])
        for side in ("target", "control"):
            source_key = f"{source_domain}_{side}"
            target_key = f"{target_domain}_{side}"
            if source_key not in localizer_hs:
                raise KeyError(f"Missing source localizer array for domain-swap control: {source_key}")
            swapped[target_key] = localizer_hs[source_key]
    return swapped


def _require_localizer_arrays(localizer_hs: dict[str, np.ndarray], *, context: str) -> None:
    missing = [
        f"{domain}_{side}"
        for domain in CATEGORIES
        for side in ("target", "control")
        if f"{domain}_{side}" not in localizer_hs
    ]
    if missing:
        raise KeyError(f"Missing required localizer arrays in {context}: {', '.join(missing)}")


def _validate_localizer_methods(methods: list[str]) -> None:
    allowed = {
        "t_test",
        "signed_t_test",
        "dim",
        "layer_unit_abs_t",
        "layer_unit_signed_t",
        "layer_unit_dim",
    }
    unknown = [method for method in methods if method not in allowed]
    if unknown:
        raise ValueError(
            f"Unsupported localizer method(s): {', '.join(unknown)}. "
            f"Supported methods for these paper controls: {', '.join(sorted(allowed))}"
        )


def _phase1_key_for_method(method: str) -> str:
    _validate_localizer_methods([method])
    return "neuron_sets" if method == "t_test" else f"{method}_neuron_sets"


def _validate_domains(domains: list[str]) -> None:
    unknown = [domain for domain in domains if domain not in CATEGORIES]
    if unknown:
        raise ValueError(f"Unsupported domain(s): {', '.join(unknown)}. Supported domains: {', '.join(CATEGORIES)}")


def _parse_domain_map(value: str | None) -> dict[str, str] | None:
    if not value:
        return None
    mapping = {}
    for part in _csv(value):
        if "=" not in part:
            raise ValueError(f"Domain map entries must look like target=source, got {part!r}")
        target, source = [piece.strip() for piece in part.split("=", 1)]
        if target not in CATEGORIES or source not in CATEGORIES:
            raise ValueError(f"Unsupported domain map entry: {part!r}")
        if target == source:
            raise ValueError(f"Domain-swap control requires different source and target domains: {part!r}")
        mapping[target] = source
    missing = [domain for domain in CATEGORIES if domain not in mapping]
    if missing:
        raise ValueError(f"Domain map missing target domains: {', '.join(missing)}")
    return mapping


def _split_eval_texts_from_config(
    config: dict,
    *,
    debug: bool,
    max_per_domain: int,
    heldout_fraction: float,
    seed: int,
) -> tuple[dict[str, list[str]], dict[str, list[str]], dict]:
    if not 0.0 < heldout_fraction < 1.0:
        raise ValueError("--heldout-fraction must be between 0 and 1")
    rng = random.Random(seed)
    analysis_sets = load_analysis_sets(config, debug=debug)
    selection: dict[str, list[str]] = {}
    heldout: dict[str, list[str]] = {}
    manifest = {
        "seed": seed,
        "heldout_fraction": heldout_fraction,
        "domains": {},
    }
    for domain in CATEGORIES:
        samples = list(analysis_sets.get(domain, []))[:max_per_domain]
        rng.shuffle(samples)
        if len(samples) < 2:
            raise ValueError(
                f"Need at least two evaluation samples for held-out k validation in {domain}; "
                f"found {len(samples)}"
            )
        n_heldout = max(1, int(round(len(samples) * heldout_fraction)))
        n_heldout = min(n_heldout, len(samples) - 1)
        heldout_samples = samples[:n_heldout]
        selection_samples = samples[n_heldout:]
        selection[domain] = [sample.text for sample in selection_samples]
        heldout[domain] = [sample.text for sample in heldout_samples]
        manifest["domains"][domain] = {
            "total": len(samples),
            "selection": len(selection_samples),
            "heldout": len(heldout_samples),
        }
    return selection, heldout, manifest


def _summarize_heldout_k(selection_exp1: dict, heldout_exp1: dict) -> dict:
    out = {"selection_rule": "choose k* maximizing target_effect on selection split", "domains": {}}
    heldout_available = _heldout_available_k(heldout_exp1)
    for domain in CATEGORIES:
        best = None
        for k in _heldout_available_k(selection_exp1):
            effect = _exp1_target_effect(selection_exp1, domain, k)
            if effect is None:
                raise ValueError(f"Selection sweep for {domain} at k={k} is missing target effect inputs")
            if best is None or effect > best["selection_target_effect"]:
                best = {"k": int(k), "selection_target_effect": float(effect)}
        if best is None:
            raise ValueError(f"No valid selection k* found for held-out validation domain {domain}")
        if best["k"] not in heldout_available:
            raise ValueError(f"Selection k*={best['k']} for {domain} is missing from held-out sweep")
        k = best["k"]
        matrix = extract_cross_task_matrix(heldout_exp1, k)
        heldout_target_effect = _exp1_target_effect(heldout_exp1, domain, k)
        heldout_self_delta = _exp1_self_delta(heldout_exp1, domain, k)
        heldout_random_delta = _exp1_random_delta(heldout_exp1, domain, k)
        heldout_ic = matrix.get("IC", {}).get(domain)
        heldout_ic_p = matrix.get("IC_pvalue_permutation", {}).get(domain)
        heldout_sigma_self = matrix.get("sigma_matrix", {}).get(domain, {}).get(domain)
        required_values = {
            "heldout_target_effect": heldout_target_effect,
            "heldout_self_delta": heldout_self_delta,
            "heldout_random_delta": heldout_random_delta,
            "heldout_ic": heldout_ic,
            "heldout_ic_p": heldout_ic_p,
            "heldout_sigma_self": heldout_sigma_self,
        }
        missing_values = [name for name, value in required_values.items() if value is None]
        if missing_values:
            raise ValueError(f"Held-out summary for {domain} at k={k} is missing: {', '.join(missing_values)}")
        best.update(
            {
                "heldout_target_effect": heldout_target_effect,
                "heldout_self_delta": heldout_self_delta,
                "heldout_random_delta": heldout_random_delta,
                "heldout_ic": heldout_ic,
                "heldout_ic_p": heldout_ic_p,
                "heldout_ic_ci95": matrix.get("IC_ci95", {}).get(domain),
                "heldout_sigma_self": heldout_sigma_self,
            }
        )
        out["domains"][domain] = best
    return out


def _heldout_available_k(exp1: dict) -> list[int]:
    out: set[int] = set()
    for domain in CATEGORIES:
        out.update(int(k) for k in exp1.get(domain, {}).get("sweep", {}))
    return sorted(out)


def _exp1_target_effect(exp1: dict, domain: str, k: int) -> float | None:
    self_delta = _exp1_self_delta(exp1, domain, k)
    random_delta = _exp1_random_delta(exp1, domain, k)
    if self_delta is None or random_delta is None:
        return None
    return float(self_delta - random_delta)


def _exp1_self_delta(exp1: dict, domain: str, k: int) -> float | None:
    baseline = exp1.get(domain, {}).get("baseline", {}).get(domain, {}).get("loss")
    row = exp1.get(domain, {}).get("sweep", {}).get(str(k))
    loss = _domain_loss(row.get("domain_specific", {}) if row else {}, domain)
    if baseline is None or loss is None:
        return None
    return float(loss - baseline)


def _exp1_random_delta(exp1: dict, domain: str, k: int) -> float | None:
    baseline = exp1.get(domain, {}).get("baseline", {}).get(domain, {}).get("loss")
    row = exp1.get(domain, {}).get("sweep", {}).get(str(k))
    if baseline is None or not row:
        return None
    losses = [_domain_loss(run, domain) for run in row.get("random_runs", [])]
    losses = [loss for loss in losses if loss is not None]
    if not losses:
        return None
    return float(np.mean(losses) - baseline)


def _domain_loss(payload: dict, domain: str) -> float | None:
    row = payload.get(domain) if isinstance(payload, dict) else None
    if isinstance(row, dict) and row.get("loss") is not None:
        return float(row["loss"])
    if isinstance(row, (int, float)):
        return float(row)
    return None


def _write_heldout_k_csv(summary: dict, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "domain",
            "k",
            "selection_target_effect",
            "heldout_target_effect",
            "heldout_self_delta",
            "heldout_random_delta",
            "heldout_ic",
            "heldout_ic_p",
            "heldout_sigma_self",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for domain, payload in summary.get("domains", {}).items():
            writer.writerow({"domain": domain, **{field: payload.get(field) for field in fieldnames if field != "domain"}})


def _generate_continuations(
    model,
    tokenizer,
    prompts: list[str],
    *,
    max_new_tokens: int,
    max_length: int,
    batch_size: int,
) -> list[str]:
    import torch

    device = next(model.parameters()).device
    out: list[str] = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start:start + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=False)
        prompt_width = inputs["input_ids"].shape[1]
        if prompt_width + max_new_tokens > max_length:
            raise ValueError(
                f"Generation competence prompt exceeds max_length={max_length}: "
                f"prompt_tokens={prompt_width}, max_new_tokens={max_new_tokens}. "
                "Increase --max-length rather than silently truncating."
            )
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        for row in generated[:, prompt_width:]:
            out.append(tokenizer.decode(row, skip_special_tokens=True).strip())
    return out


def _choice_candidates(domain: str, sample, domain_samples: list) -> list[dict[str, object]]:
    if domain == "reasoning":
        return _labeled_option_candidates(domain, sample, score_labels=True)
    if domain == "emotion":
        answer = str(sample.meta.get("emotion_label") or sample.meta.get("ekman_label") or "").strip()
        if not answer:
            raise ValueError("Emotion forced-choice sample is missing emotion_label/ekman_label.")
        labels = EKMAN if sample.meta.get("ekman_label") else ENVENT_EMOTIONS
        return [
            {
                "label": label,
                "text": label,
                "score_text": label,
                "correct": _normalize_answer(label) == _normalize_answer(answer),
            }
            for label in labels
        ]
    if domain == "tom":
        return _tom_choice_candidates(sample, domain_samples)
    raise ValueError(f"Forced-choice competence is not defined for domain {domain!r}")


def _labeled_option_candidates(domain: str, sample, *, score_labels: bool) -> list[dict[str, object]]:
    options = sample.meta.get("options") or {}
    if not isinstance(options, dict) or len(options) < 2:
        raise ValueError(f"{domain} forced-choice sample must provide at least two options in metadata.")
    answer = str(sample.meta.get("answer", "")).strip()
    if not answer:
        raise ValueError(f"{domain} forced-choice sample is missing answer in metadata.")
    out = []
    for label in sorted(options):
        option_text = str(options[label]).strip()
        label_text = str(label).strip()
        if not label_text or not option_text:
            raise ValueError(f"{domain} forced-choice options must have non-empty labels and text.")
        correct = (
            _normalize_answer(answer) == _normalize_answer(label_text)
            or _normalize_answer(answer) == _normalize_answer(option_text)
        )
        out.append(
            {
                "label": label_text,
                "text": option_text,
                "score_text": label_text if score_labels else option_text,
                "correct": correct,
            }
        )
    if not any(bool(row["correct"]) for row in out):
        raise ValueError(f"{domain} forced-choice answer {answer!r} does not match any candidate option.")
    return out


def _tom_choice_candidates(sample, domain_samples: list) -> list[dict[str, object]]:
    source = str(sample.meta.get("source", ""))
    options = sample.meta.get("options") or {}
    if isinstance(options, dict) and len(options) >= 2:
        # Social IQa prompts request a label. BigToM prompts do not show labels, so
        # score the answer strings directly.
        score_labels = source == "social_iqa"
        return _labeled_option_candidates("tom", sample, score_labels=score_labels)

    answer = str(sample.meta.get("answer", "")).strip()
    answer_norm = _normalize_answer(answer)
    if answer_norm in {"yes", "no"}:
        labels = ["yes", "no"]
    elif answer_norm in {"true", "false"}:
        labels = ["true", "false"]
    else:
        raise ValueError(
            "ToM forced-choice sample has no explicit options and is not a known binary yes/no or true/false item. "
            f"source={source!r}, answer={answer!r}"
        )
    del domain_samples
    return [
        {
            "label": label,
            "text": label,
            "score_text": label,
            "correct": _normalize_answer(label) == answer_norm,
        }
        for label in labels
    ]


def _accepted_answers(domain: str, sample) -> list[str]:
    meta = sample.meta
    if domain == "reasoning":
        answer = str(meta.get("answer", "")).strip()
        options = meta.get("options") or {}
        accepted = [answer]
        if answer in options:
            accepted.append(str(options[answer]))
        return [value for value in accepted if value]
    if domain == "emotion":
        answer = str(meta.get("emotion_label") or meta.get("ekman_label") or "").strip()
        return [answer] if answer else []
    if domain == "tom":
        answer = str(meta.get("answer", "")).strip()
        options = meta.get("options") or {}
        accepted = [answer]
        if answer in options:
            accepted.append(str(options[answer]))
        return [value for value in accepted if value]
    return []


def _parse_prediction(domain: str, continuation: str, sample) -> str:
    text = continuation.strip()
    if domain == "reasoning":
        options = sample.meta.get("options") or {}
        match = re.search(r"\b([ABCD])\b", text, flags=re.IGNORECASE)
        if match:
            return match.group(1).upper()
        for label, option in options.items():
            if _normalize_answer(str(option)) in _normalize_answer(text[:80]):
                return str(label)
    if domain == "emotion":
        emotions = {
            "anger", "boredom", "disgust", "fear", "guilt", "joy", "neutral",
            "pride", "relief", "sadness", "shame", "surprise", "trust",
        }
        tokens = re.findall(r"[A-Za-z-]+", text.lower())
        for token in tokens[:8]:
            if token in emotions:
                return token
    return text.splitlines()[0].strip() if text else ""


def _prediction_matches(prediction: str, accepted: list[str]) -> bool:
    pred = _normalize_answer(prediction)
    accepted_norm = [_normalize_answer(answer) for answer in accepted]
    return any(pred == answer or pred.startswith(answer + " ") for answer in accepted_norm if answer)


def _normalize_answer(value: str) -> str:
    value = value.lower().strip()
    value = re.sub(r"^[\"'`]+|[\"'`]+$", "", value)
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return " ".join(value.split())


def _write_competence_csv(payload: dict, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["model", "domain", "scoring", "choice_normalization", "n", "correct", "accuracy", "status"],
        )
        writer.writeheader()
        model = payload.get("model")
        for domain, row in payload.get("domains", {}).items():
            writer.writerow(
                {
                    "model": model,
                    "domain": domain,
                    "scoring": row.get("scoring", payload.get("scoring")),
                    "choice_normalization": row.get("choice_normalization", payload.get("choice_normalization")),
                    "n": row.get("n"),
                    "correct": row.get("correct"),
                    "accuracy": row.get("accuracy"),
                    "status": row.get("status", "ok" if row.get("n") else "not_applicable_or_unlabeled"),
                }
            )


def _experiments_for_localizer(experiments: list[str], method: str) -> list[str]:
    if method.startswith("layer_unit_"):
        return [experiment for experiment in experiments if experiment == "ablation"]
    if method == "t_test":
        return experiments
    mask_dependent = {"ablation", "layer_tracing", "steering", "probe"}
    return [experiment for experiment in experiments if experiment in mask_dependent]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="brainlike-eval")
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run")
    run.add_argument("--config", default="configs/default.yaml")
    run.add_argument("--phases", default="all")
    run.add_argument("--debug", action="store_true")
    run.add_argument("--skip-extraction", action="store_true")
    run.add_argument("--random-init", action="store_true")
    run.add_argument("--outputs-dir", default=None)
    run.add_argument("--emotion-localizer", choices=["envent_appraisal", "goemotions"], default=None)
    run.add_argument("--pooling", choices=["last_token", "mean"], default=None)
    run.add_argument("--phase4-localizers", default=None)
    run.set_defaults(func=run_command)

    plot = sub.add_parser("plot")
    plot.add_argument("--results-dir", required=True)
    plot.add_argument("--figures-dir", required=True)
    plot.add_argument("--random-results-dir", default=None)
    plot.add_argument("--hidden-states-dir", default=None)
    plot.add_argument("--random-hidden-states-dir", default=None)
    plot.add_argument("--max-tsne-per-domain", type=int, default=250)
    plot.add_argument("--formats", default="png,pdf")
    plot.set_defaults(func=plot_command)

    plot_agg = sub.add_parser("plot-aggregate")
    plot_agg.add_argument("--results-root", required=True)
    plot_agg.add_argument("--figures-dir", required=True)
    plot_agg.add_argument("--pattern", default="*_n500_prontoqa_bigtom")
    plot_agg.add_argument("--model-prefix", default=None)
    plot_agg.add_argument("--require-dim", action="store_true")
    plot_agg.add_argument("--p-threshold", type=float, default=0.001)
    plot_agg.add_argument("--formats", default="png,pdf")
    plot_agg.set_defaults(func=plot_aggregate_command)

    causal = sub.add_parser("causal")
    causal.add_argument("--config", default="configs/default.yaml")
    causal.add_argument("--run-tag", default=None)
    causal.add_argument("--hidden-states-dir", default=None)
    causal.add_argument("--results-dir", default=None)
    causal.add_argument("--outputs-dir", default=None)
    causal.add_argument("--experiments", default=None)
    causal.add_argument("--k-values", default=None)
    causal.add_argument("--alphas", default=None)
    causal.add_argument("--localizer-methods", default=None)
    causal.add_argument("--n-random", type=int, default=None)
    causal.add_argument("--max-eval-samples", type=int, default=None)
    causal.add_argument("--batch-size", type=int, default=None)
    causal.add_argument("--debug", action="store_true")
    causal.add_argument("--random-init", action="store_true")
    causal.set_defaults(func=causal_command)

    null = sub.add_parser("null-localizer")
    null.add_argument("--config", default="configs/default.yaml")
    null.add_argument("--hidden-states-dir", required=True)
    null.add_argument("--results-dir", required=True)
    null.add_argument("--control-dir", default=None)
    null.add_argument("--outputs-dir", default=None)
    null.add_argument("--control-type", choices=["shuffled-labels", "shuffled_labels", "domain-swap", "domain_swap"], default="shuffled-labels")
    null.add_argument("--domain-map", default=None, help="For domain-swap controls, comma list like language=reasoning,reasoning=emotion,emotion=tom,tom=language")
    null.add_argument("--experiments", default="ablation")
    null.add_argument("--k-values", default=None)
    null.add_argument("--alphas", default=None)
    null.add_argument("--localizer-methods", default=None)
    null.add_argument("--n-random", type=int, default=None)
    null.add_argument("--max-eval-samples", type=int, default=None)
    null.add_argument("--batch-size", type=int, default=None)
    null.add_argument("--seed", type=int, default=42)
    null.add_argument("--debug", action="store_true")
    null.add_argument("--random-init", action="store_true")
    null.set_defaults(func=null_localizer_command)

    heldout = sub.add_parser("heldout-k")
    heldout.add_argument("--config", default="configs/default.yaml")
    heldout.add_argument("--hidden-states-dir", required=True)
    heldout.add_argument("--results-dir", required=True)
    heldout.add_argument("--control-dir", default=None)
    heldout.add_argument("--outputs-dir", default=None)
    heldout.add_argument("--heldout-fraction", type=float, default=0.5)
    heldout.add_argument("--k-values", default=None)
    heldout.add_argument("--localizer-methods", default=None)
    heldout.add_argument("--n-random", type=int, default=None)
    heldout.add_argument("--max-eval-samples", type=int, default=None)
    heldout.add_argument("--batch-size", type=int, default=None)
    heldout.add_argument("--seed", type=int, default=42)
    heldout.add_argument("--debug", action="store_true")
    heldout.add_argument("--random-init", action="store_true")
    heldout.set_defaults(func=heldout_k_command)

    contrastive = sub.add_parser("contrastive-causal")
    contrastive.add_argument("--config", default="configs/default.yaml")
    contrastive.add_argument("--hidden-states-dir", required=True)
    contrastive.add_argument("--results-dir", required=True)
    contrastive.add_argument("--output-dir", default=None)
    contrastive.add_argument("--outputs-dir", default=None)
    contrastive.add_argument("--domains", default="language")
    contrastive.add_argument("--localizer-methods", default="layer_unit_abs_t,layer_unit_signed_t,layer_unit_dim")
    contrastive.add_argument("--k-values", default=None)
    contrastive.add_argument("--n-random", type=int, default=None)
    contrastive.add_argument("--heldout-fraction", type=float, default=0.5)
    contrastive.add_argument("--max-eval-samples", type=int, default=100)
    contrastive.add_argument("--max-length", type=int, default=None)
    contrastive.add_argument("--batch-size", type=int, default=None)
    contrastive.add_argument("--seed", type=int, default=42)
    contrastive.add_argument("--debug", action="store_true")
    contrastive.add_argument("--random-init", action="store_true")
    contrastive.set_defaults(func=contrastive_causal_command)

    competence = sub.add_parser("competence")
    competence.add_argument("--config", default="configs/default.yaml")
    competence.add_argument("--outputs-dir", default=None)
    competence.add_argument("--output", required=True)
    competence.add_argument("--domains", default="reasoning,emotion,tom")
    competence.add_argument("--scoring", choices=["forced-choice", "forced_choice", "generation"], default="forced-choice")
    competence.add_argument("--choice-normalization", choices=["avg_logprob", "sum_logprob"], default="avg_logprob")
    competence.add_argument("--max-samples", type=int, default=100)
    competence.add_argument("--max-length", type=int, default=None)
    competence.add_argument("--max-new-tokens", type=int, default=16)
    competence.add_argument("--keep-examples", type=int, default=20)
    competence.add_argument("--batch-size", type=int, default=None)
    competence.add_argument("--debug", action="store_true")
    competence.add_argument("--random-init", action="store_true")
    competence.set_defaults(func=competence_command)

    directions = sub.add_parser("directions")
    directions.add_argument("--hidden-states-dir", required=True)
    directions.add_argument("--results-dir", required=True)
    directions.add_argument("--layer", type=int, default=-1)
    directions.add_argument("--top-k-percent", type=float, default=1.0)
    directions.add_argument("--methods", default="dim,mean_diff,leace")
    directions.set_defaults(func=directions_command)

    substrates = sub.add_parser("substrates")
    substrates.add_argument("--results-dir", required=True)
    substrates.add_argument("--hidden-states-dir", default=None)
    substrates.add_argument("--methods", default="t_test,dim")
    substrates.add_argument("--layer", type=int, default=-1)
    substrates.set_defaults(func=substrates_command)

    robust = sub.add_parser("robustness")
    robust.add_argument("--hidden-states-dir", required=True)
    robust.add_argument("--results-dir", required=True)
    robust.add_argument("--experiments", default=None)
    robust.add_argument("--n-permutations", type=int, default=200)
    robust.add_argument("--top-k-percent", type=float, default=1.0)
    robust.add_argument("--topk-grid", default="0.5,1,2,5,10")
    robust.add_argument("--downsample-n", type=int, default=240)
    robust.add_argument("--hidden-size", type=int, default=4096)
    robust.set_defaults(func=robustness_command)

    components = sub.add_parser("components")
    components.add_argument("--config", default="configs/default.yaml")
    components.add_argument("--results-dir", default=None)
    components.add_argument("--outputs-dir", default=None)
    components.add_argument("--components", default="residual,attention_head,attention_output,mlp_gate,mlp_intermediate")
    components.add_argument("--k-percents", default="1.0,5.0,10.0")
    components.add_argument("--n-random", type=int, default=5)
    components.add_argument("--max-eval-samples", type=int, default=100)
    components.add_argument("--batch-size", type=int, default=None)
    components.add_argument("--debug", action="store_true")
    components.add_argument("--random-init", action="store_true")
    components.add_argument("--skip-ablation", action="store_true")
    components.set_defaults(func=components_command)

    summarize = sub.add_parser("summarize")
    summarize.add_argument("--results-dir", required=True)
    summarize.add_argument("--json", default=None)
    summarize.set_defaults(func=summarize_command)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level.upper()), format="%(levelname)s %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
