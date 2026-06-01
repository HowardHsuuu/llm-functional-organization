from __future__ import annotations

import argparse
import csv
import logging
import re
from pathlib import Path

import numpy as np

from brainlike_eval.config import load_config, output_dirs, run_tag
from brainlike_eval.data.loaders import load_analysis_sets, load_benchmark_sets
from brainlike_eval.evaluation import accepted_answers, evaluate_forced_choice_samples
from brainlike_eval.io import save_json
from brainlike_eval.models.hidden_states import load_model_and_tokenizer
from brainlike_eval.phases.benchmark_steering import run_benchmark_steering_validation
from brainlike_eval.phases.benchmark_specificity import run_benchmark_specificity_validation
from brainlike_eval.phases.organization import run_organization_analysis, run_organization_controls
from brainlike_eval.phases.localization import CATEGORIES
from brainlike_eval.pipeline import extract_hidden_state_cache
from brainlike_eval.pipeline import load_analysis_arrays, load_localizer_arrays


FRAMEWORK_VALIDATION_ALIASES = {
    "specificity": "benchmark-specificity",
    "dissociation": "benchmark-specificity",
    "benchmark-specificity": "benchmark-specificity",
}


def _load_pipeline_config(args: argparse.Namespace) -> dict:
    config = load_config(args.config)
    if args.outputs_dir:
        config["paths"]["outputs_dir"] = args.outputs_dir
    if args.emotion_localizer:
        config["data"]["emotion"]["localizer"] = args.emotion_localizer
    if args.pooling:
        config["model"]["pooling"] = args.pooling
    return config


def extract_command(args: argparse.Namespace) -> None:
    config = _load_pipeline_config(args)
    extract_hidden_state_cache(
        config,
        debug=args.debug,
        random_init=args.random_init,
    )


def framework_command(args: argparse.Namespace) -> None:
    """Run the public framework path: hidden states, then selected validations.

    Candidate substrates are localized inside each validation endpoint from
    cached target/control hidden-state arrays.
    """
    config = _load_pipeline_config(args)
    domains = _csv(args.domains) if args.domains else CATEGORIES
    _validate_domains(domains)
    methods = _csv(args.localizer_methods)
    _validate_final_layer_unit_methods(methods, command="framework")
    steps = _framework_steps(args.steps)
    validations = _framework_validation_names(args.validations)

    tag = run_tag(config, debug=args.debug, random_init=args.random_init)
    dirs = output_dirs(config, tag)
    hidden_dir = dirs["hidden_states"]
    results_dir = dirs["results"]
    output_root = Path(args.output_dir) if args.output_dir else results_dir / _framework_output_name(methods)
    output_root.mkdir(parents=True, exist_ok=True)

    if "hidden-states" in steps:
        if args.force_extract or not _hidden_state_cache_complete(hidden_dir, domains):
            logging.info("extracting hidden states for %s", tag)
            extract_hidden_state_cache(
                config,
                debug=args.debug,
                random_init=args.random_init,
            )
        else:
            logging.info("hidden-state cache complete, skipping extraction: %s", hidden_dir)

    pending: list[str] = []
    skipped: list[str] = []
    if "validation" in steps:
        pending = [
            validation
            for validation in validations
            if args.rerun_existing or not _framework_validation_complete(output_root, validation)
        ]
        skipped = [validation for validation in validations if validation not in pending]
        for validation in skipped:
            logging.info("validation already exists, skipping %s: %s", validation, _framework_validation_file(output_root, validation))

    manifest = {
        "run_tag": tag,
        "model": config["model"]["name"],
        "hidden_states_dir": str(hidden_dir),
        "results_dir": str(results_dir),
        "output_root": str(output_root),
        "steps": steps,
        "domains": domains,
        "localizer_methods": methods,
        "validations": validations,
        "skipped_validations": skipped,
        "pending_validations": pending,
    }
    save_json(manifest, output_root / "framework_manifest.json")

    localizer_hs = None
    analysis_hs = None

    if ("validation" in steps and pending) or "organization" in steps:
        if not _hidden_state_cache_complete(hidden_dir, domains):
            raise FileNotFoundError(
                f"Hidden-state cache is incomplete at {hidden_dir}. "
                "Run with --steps hidden-states,validation,organization or run brainlike-eval extract first."
            )
        localizer_hs = load_localizer_arrays(hidden_dir)
        analysis_hs = load_analysis_arrays(hidden_dir)
        _require_localizer_arrays(localizer_hs, context=f"hidden states at {hidden_dir}")
        if not analysis_hs:
            raise KeyError(f"Missing analysis arrays in hidden states at {hidden_dir}")

    k_values = [int(x) for x in _csv(args.k_values)]
    if "validation" in steps and pending:
        model, tokenizer = load_model_and_tokenizer(
            config["model"]["name"],
            dtype=config["model"]["dtype"],
            random_init=args.random_init,
            output_hidden_states=False,
            loader=config["model"].get("loader"),
            attn_implementation=config["model"].get("attn_implementation"),
        )
        for validation in pending:
            validation_dir = output_root / validation
            logging.info("running %s -> %s", validation, validation_dir)
            if validation == "benchmark-specificity":
                run_benchmark_specificity_validation(
                    model,
                    tokenizer,
                    config,
                    localizer_hs,
                    analysis_hs,
                    validation_dir,
                    domains=domains,
                    localizer_methods=methods,
                    k_values=k_values,
                    n_random=args.specificity_random,
                    random_control=args.random_control,
                    max_length=args.max_length,
                    batch_size=args.batch_size or config.get("causal_validation", {}).get("batch_size", config["model"]["batch_size"]),
                    choice_normalization=args.choice_normalization,
                    score_metric=args.score_metric,
                    max_eval_samples=args.max_eval_samples,
                    seed=args.seed,
                    debug=args.debug,
                )
            else:
                raise AssertionError(f"Unexpected validation: {validation}")

    if "organization" in steps:
        organization_file = output_root / "organization" / "organization_analysis.json"
        if organization_file.exists() and not args.rerun_existing:
            logging.info("organization analysis already exists, skipping: %s", organization_file)
        else:
            if not args.selected_k:
                raise ValueError("framework organization step requires --selected-k.")
            selected_k = _selected_k_map(args.selected_k, domains=domains)
            run_organization_analysis(
                localizer_hs,
                analysis_hs,
                output_root / "organization",
                domains=domains,
                localizer_methods=methods,
                selected_k=selected_k,
            )


def benchmark_specificity_command(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    if args.outputs_dir:
        config["paths"]["outputs_dir"] = args.outputs_dir
    hidden_dir = Path(args.hidden_states_dir)
    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir) if args.output_dir else results_dir / "benchmark_specificity"
    localizer_hs = load_localizer_arrays(hidden_dir)
    analysis_hs = load_analysis_arrays(hidden_dir)
    _require_localizer_arrays(localizer_hs, context=f"hidden states at {hidden_dir}")
    if not analysis_hs:
        raise KeyError(f"Missing analysis arrays in hidden states at {hidden_dir}")

    methods = _csv(args.localizer_methods) if args.localizer_methods else ["layer_unit_abs_t"]
    _validate_final_layer_unit_methods(methods, command="benchmark-specificity")
    domains = _csv(args.domains) if args.domains else CATEGORIES
    _validate_domains(domains)
    model, tokenizer = load_model_and_tokenizer(
        config["model"]["name"],
        dtype=config["model"]["dtype"],
        random_init=args.random_init,
        output_hidden_states=False,
        loader=config["model"].get("loader"),
        attn_implementation=config["model"].get("attn_implementation"),
    )
    validation_cfg = config.get("causal_validation", {})
    result = run_benchmark_specificity_validation(
        model,
        tokenizer,
        config,
        localizer_hs,
        analysis_hs,
        output_dir,
        domains=domains,
        localizer_methods=methods,
        k_values=[int(x) for x in _csv(args.k_values)] if args.k_values else validation_cfg.get("k_values", [10, 50, 100, 200, 500]),
        n_random=args.n_random,
        random_control=args.random_control,
        max_length=args.max_length or config["model"]["max_seq_length"],
        batch_size=args.batch_size or validation_cfg.get("batch_size", config["model"]["batch_size"]),
        choice_normalization=args.choice_normalization,
        score_metric=args.score_metric,
        max_eval_samples=args.max_eval_samples,
        seed=args.seed,
        debug=args.debug,
    )
    logging.info("wrote benchmark specificity validation to %s", output_dir)
    logging.info("benchmark specificity methods: %s", ", ".join(result.get("methods", {}).keys()))


def benchmark_steering_command(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    if args.outputs_dir:
        config["paths"]["outputs_dir"] = args.outputs_dir
    hidden_dir = Path(args.hidden_states_dir)
    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir) if args.output_dir else results_dir / "benchmark_steering"
    localizer_hs = load_localizer_arrays(hidden_dir)
    _require_localizer_arrays(localizer_hs, context=f"hidden states at {hidden_dir}")

    methods = _csv(args.localizer_methods) if args.localizer_methods else ["layer_unit_abs_t"]
    _validate_final_layer_unit_methods(methods, command="benchmark-steering")
    domains = _csv(args.domains) if args.domains else CATEGORIES
    _validate_domains(domains)
    model, tokenizer = load_model_and_tokenizer(
        config["model"]["name"],
        dtype=config["model"]["dtype"],
        random_init=args.random_init,
        output_hidden_states=False,
        loader=config["model"].get("loader"),
        attn_implementation=config["model"].get("attn_implementation"),
    )
    validation_cfg = config.get("causal_validation", {})
    result = run_benchmark_steering_validation(
        model,
        tokenizer,
        config,
        localizer_hs,
        {},
        output_dir,
        domains=domains,
        localizer_methods=methods,
        k_values=[int(x) for x in _csv(args.k_values)] if args.k_values else validation_cfg.get("k_values", [10, 50, 100, 200, 500]),
        alphas=[float(x) for x in _csv(args.alphas)] if args.alphas else validation_cfg.get("alphas", [-1, 0, 1]),
        max_length=args.max_length or config["model"]["max_seq_length"],
        batch_size=args.batch_size or validation_cfg.get("batch_size", config["model"]["batch_size"]),
        choice_normalization=args.choice_normalization,
        score_metric=args.score_metric,
        max_eval_samples=args.max_eval_samples,
        normalize_direction=args.normalize_direction,
        debug=args.debug,
    )
    logging.info("wrote benchmark steering validation to %s", output_dir)
    logging.info("benchmark steering methods: %s", ", ".join(result.get("methods", {}).keys()))


def organization_command(args: argparse.Namespace) -> None:
    hidden_dir = Path(args.hidden_states_dir)
    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir) if args.output_dir else results_dir / "organization"
    domains = _csv(args.domains) if args.domains else CATEGORIES
    _validate_domains(domains)
    methods = _csv(args.localizer_methods) if args.localizer_methods else ["layer_unit_abs_t"]
    _validate_final_layer_unit_methods(methods, command="organization")

    localizer_hs = load_localizer_arrays(hidden_dir)
    analysis_hs = load_analysis_arrays(hidden_dir)
    _require_localizer_arrays(localizer_hs, context=f"hidden states at {hidden_dir}")
    if not analysis_hs:
        raise KeyError(f"Missing analysis arrays in hidden states at {hidden_dir}")

    selected_k = _selected_k_map(args.selected_k, domains=domains) if args.selected_k else None
    if not selected_k:
        raise ValueError("organization requires --selected-k.")
    if len(methods) != 1:
        raise ValueError("--selected-k requires exactly one --localizer-methods value.")

    result = run_organization_analysis(
        localizer_hs,
        analysis_hs,
        output_dir,
        domains=domains,
        localizer_methods=methods,
        selected_k=selected_k,
    )
    logging.info("wrote organization analysis to %s", output_dir)
    logging.info(
        "organization substrates: %s",
        ", ".join(f"{domain}:{row.get('method')}@k={row.get('k')}" for domain, row in result.get("substrates", {}).items()),
    )


def organization_controls_command(args: argparse.Namespace) -> None:
    hidden_dir = Path(args.hidden_states_dir)
    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir) if args.output_dir else results_dir / "organization_controls"
    domains = _csv(args.domains) if args.domains else CATEGORIES
    _validate_domains(domains)
    methods = _csv(args.localizer_methods) if args.localizer_methods else ["layer_unit_abs_t"]
    _validate_final_layer_unit_methods(methods, command="organization-controls")

    localizer_hs = load_localizer_arrays(hidden_dir)
    analysis_hs = load_analysis_arrays(hidden_dir)
    _require_localizer_arrays(localizer_hs, context=f"hidden states at {hidden_dir}")
    if not analysis_hs:
        raise KeyError(f"Missing analysis arrays in hidden states at {hidden_dir}")

    selected_k = _selected_k_map(args.selected_k, domains=domains) if args.selected_k else None
    if not selected_k:
        raise ValueError("organization-controls requires --selected-k.")
    if len(methods) != 1:
        raise ValueError("--selected-k requires exactly one --localizer-methods value.")

    result = run_organization_controls(
        localizer_hs,
        analysis_hs,
        output_dir,
        domains=domains,
        localizer_methods=methods,
        selected_k=selected_k,
        controls=_csv(args.controls),
        n_random=args.n_random,
        seed=args.seed,
        n_per_domain=None if args.n_per_domain <= 0 else args.n_per_domain,
    )
    logging.info("wrote organization controls to %s", output_dir)
    logging.info("organization controls: %s", ", ".join(result.get("controls", [])))


def competence_command(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    if args.outputs_dir:
        config["paths"]["outputs_dir"] = args.outputs_dir
    scoring = args.scoring.replace("-", "_")
    domains = _csv(args.domains) or CATEGORIES
    _validate_domains(domains)
    model, tokenizer = load_model_and_tokenizer(
        config["model"]["name"],
        dtype=config["model"]["dtype"],
        random_init=args.random_init,
        output_hidden_states=False,
        loader=config["model"].get("loader"),
        attn_implementation=config["model"].get("attn_implementation"),
    )
    sample_source = args.sample_source
    if sample_source == "benchmark":
        sample_sets = load_benchmark_sets(config, debug=args.debug, domains=domains)
    elif sample_source == "analysis":
        sample_sets = load_analysis_sets(config, debug=args.debug)
    else:
        raise ValueError(f"Unsupported competence sample source: {sample_source}")
    out = {
        "model": config["model"]["name"],
        "scoring": scoring,
        "sample_source": sample_source,
        "choice_normalization": args.choice_normalization if scoring == "forced_choice" else None,
        "domains": {},
        "note": (
            "Competence is evaluated with forced-choice conditional likelihood by default, "
            "which is appropriate for base and instruct models. Paper competence uses benchmark "
            "samples by default, matching the specificity endpoint. Benchmark-source language "
            "competence uses BLiMP minimal-pair sentence likelihood. Generation scoring and "
            "analysis-sample scoring are available only as explicit diagnostics; language analysis "
            "samples are unlabeled and are reported as not_applicable when requested."
        ),
    }
    for domain in domains:
        samples = sample_sets.get(domain, [])
        if not samples:
            raise ValueError(f"No competence samples found for requested domain {domain!r} from {sample_source!r}.")
        labeled = [sample for sample in samples if accepted_answers(domain, sample)]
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
    return evaluate_forced_choice_samples(
        model,
        tokenizer,
        domain,
        samples,
        max_length=max_length,
        batch_size=batch_size,
        normalize=choice_normalization,
        keep_examples=keep_examples,
    )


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
        accepted = accepted_answers(domain, sample)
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


def _csv(value: str | None) -> list[str]:
    if not value:
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def _framework_steps(value: str | None) -> list[str]:
    raw = _csv(value) if value else ["hidden-states", "validation"]
    if raw == ["all"]:
        raw = ["hidden-states", "validation", "organization"]
    aliases = {
        "hidden": "hidden-states",
        "hidden-state": "hidden-states",
        "hidden-states": "hidden-states",
        "extract": "hidden-states",
        "validation": "validation",
        "validate": "validation",
        "organization": "organization",
        "organize": "organization",
        "analysis": "organization",
    }
    steps = []
    for step in raw:
        normalized = aliases.get(step)
        if normalized is None:
            raise ValueError(
                f"Unsupported framework step {step!r}. "
                "Supported steps: hidden-states, validation, organization."
            )
        if normalized not in steps:
            steps.append(normalized)
    return steps


def _framework_validation_names(value: str | None) -> list[str]:
    raw = _csv(value) if value else ["benchmark-specificity"]
    if raw == ["all"]:
        raw = ["benchmark-specificity"]
    out = []
    for name in raw:
        normalized = FRAMEWORK_VALIDATION_ALIASES.get(name)
        if normalized is None:
            raise ValueError(
                f"Unsupported framework validation {name!r}. "
                "Supported validations: specificity/benchmark-specificity. "
                "Use the standalone benchmark-steering command for exploratory steering runs."
            )
        if normalized not in out:
            out.append(normalized)
    return out


def _framework_output_name(methods: list[str]) -> str:
    slug = "_".join(methods)
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", slug).strip("_")
    return f"framework_{slug or 'layer_unit'}"


def _hidden_state_cache_complete(hidden_dir: Path, domains: list[str]) -> bool:
    required = [f"{domain}_{side}_hidden_states.npy" for domain in domains for side in ("target", "control")]
    required += [f"{domain}_hidden_states.npy" for domain in domains]
    return all((hidden_dir / name).exists() for name in required)


def _framework_validation_file(output_root: Path, validation: str) -> Path:
    filenames = {
        "benchmark-specificity": "benchmark_specificity.json",
    }
    return output_root / validation / filenames[validation]


def _framework_validation_complete(output_root: Path, validation: str) -> bool:
    return _framework_validation_file(output_root, validation).exists()


def _selected_k_map(value: str | None, *, domains: list[str]) -> dict[str, int]:
    if not value:
        return {}
    selected: dict[str, int] = {}
    aliases = {
        "lang": "language",
        "language": "language",
        "reason": "reasoning",
        "reasoning": "reasoning",
        "md": "reasoning",
        "emotion": "emotion",
        "appraisal": "emotion",
        "emo": "emotion",
        "tom": "tom",
        "theory_of_mind": "tom",
    }
    for part in _csv(value):
        if "=" in part:
            raw_domain, raw_k = part.split("=", 1)
        elif ":" in part:
            raw_domain, raw_k = part.split(":", 1)
        else:
            raise ValueError(
                f"Could not parse --selected-k entry {part!r}. "
                "Use comma-separated domain=k pairs, e.g. language=200,reasoning=200."
            )
        domain = aliases.get(raw_domain.strip().lower())
        if domain is None:
            raise ValueError(f"Unsupported --selected-k domain {raw_domain!r}.")
        try:
            k = int(raw_k)
        except ValueError as exc:
            raise ValueError(f"Invalid --selected-k value for {domain}: {raw_k!r}") from exc
        if k <= 0:
            raise ValueError(f"--selected-k for {domain} must be positive, got {k}.")
        selected[domain] = k

    missing = [domain for domain in domains if domain not in selected]
    extra = [domain for domain in selected if domain not in domains]
    if missing or extra:
        message = []
        if missing:
            message.append(f"missing selected k for: {', '.join(missing)}")
        if extra:
            message.append(f"selected k includes domains outside --domains: {', '.join(extra)}")
        raise ValueError("--selected-k must specify exactly the requested domains; " + "; ".join(message))
    return selected


def _require_localizer_arrays(localizer_hs: dict[str, np.ndarray], *, context: str) -> None:
    missing = [
        f"{domain}_{side}"
        for domain in CATEGORIES
        for side in ("target", "control")
        if f"{domain}_{side}" not in localizer_hs
    ]
    if missing:
        raise KeyError(f"Missing required localizer arrays in {context}: {', '.join(missing)}")


def _validate_final_layer_unit_methods(methods: list[str], *, command: str) -> None:
    allowed = {"layer_unit_abs_t", "layer_unit_signed_t", "layer_unit_dim"}
    unknown = [method for method in methods if method not in allowed]
    if unknown:
        raise ValueError(
            f"{command} only supports final all-layer layer-unit localizers. "
            f"Unsupported method(s): {', '.join(unknown)}. "
            f"Supported methods: {', '.join(sorted(allowed))}"
        )


def _validate_domains(domains: list[str]) -> None:
    unknown = [domain for domain in domains if domain not in CATEGORIES]
    if unknown:
        raise ValueError(f"Unsupported domain(s): {', '.join(unknown)}. Supported domains: {', '.join(CATEGORIES)}")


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
            fieldnames=[
                "model",
                "domain",
                "sample_source",
                "scoring",
                "choice_normalization",
                "n",
                "correct",
                "accuracy",
                "status",
            ],
        )
        writer.writeheader()
        model = payload.get("model")
        for domain, row in payload.get("domains", {}).items():
            writer.writerow(
                {
                    "model": model,
                    "domain": domain,
                    "sample_source": payload.get("sample_source"),
                    "scoring": row.get("scoring", payload.get("scoring")),
                    "choice_normalization": row.get("choice_normalization", payload.get("choice_normalization")),
                    "n": row.get("n"),
                    "correct": row.get("correct"),
                    "accuracy": row.get("accuracy"),
                    "status": row.get("status", "ok" if row.get("n") else "not_applicable_or_unlabeled"),
                }
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="brainlike-eval")
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="command", required=True)

    extract = sub.add_parser("extract", help="Prepare stimuli and extract cached hidden states for validation analyses.")
    extract.add_argument("--config", default="configs/default.yaml")
    extract.add_argument("--debug", action="store_true")
    extract.add_argument("--random-init", action="store_true")
    extract.add_argument("--outputs-dir", default=None)
    extract.add_argument("--emotion-localizer", choices=["envent_appraisal", "goemotions"], default=None)
    extract.add_argument("--pooling", choices=["last_token", "mean"], default=None)
    extract.set_defaults(func=extract_command)

    framework = sub.add_parser("framework", help="Run the public hidden-state -> validation framework path.")
    framework.add_argument("--config", default="configs/default.yaml")
    framework.add_argument("--steps", default="hidden-states,validation,organization")
    framework.add_argument("--validations", default="specificity")
    framework.add_argument("--domains", default="language,reasoning,emotion,tom")
    framework.add_argument("--localizer-methods", default="layer_unit_abs_t")
    framework.add_argument("--k-values", default="10,50,100,200,500")
    framework.add_argument("--specificity-random", type=int, default=0)
    framework.add_argument("--random-control", choices=["target", "all"], default="target")
    framework.add_argument(
        "--selected-k",
        default=None,
        help="Required when --steps includes organization; comma-separated domain=k pairs.",
    )
    framework.add_argument("--choice-normalization", choices=["avg_logprob", "sum_logprob"], default="avg_logprob")
    framework.add_argument("--score-metric", choices=["mean_margin", "accuracy"], default="mean_margin")
    framework.add_argument("--max-eval-samples", type=int, default=100)
    framework.add_argument("--max-length", type=int, default=1024)
    framework.add_argument("--batch-size", type=int, default=None)
    framework.add_argument("--seed", type=int, default=42)
    framework.add_argument("--debug", action="store_true")
    framework.add_argument("--random-init", action="store_true")
    framework.add_argument("--outputs-dir", default=None)
    framework.add_argument("--output-dir", default=None)
    framework.add_argument("--emotion-localizer", choices=["envent_appraisal", "goemotions"], default=None)
    framework.add_argument("--pooling", choices=["last_token", "mean"], default=None)
    framework.add_argument("--force-extract", action="store_true")
    framework.add_argument("--rerun-existing", action="store_true")
    framework.set_defaults(func=framework_command)

    specificity = sub.add_parser("benchmark-specificity")
    specificity.add_argument("--config", default="configs/default.yaml")
    specificity.add_argument("--hidden-states-dir", required=True)
    specificity.add_argument("--results-dir", required=True)
    specificity.add_argument("--output-dir", default=None)
    specificity.add_argument("--outputs-dir", default=None)
    specificity.add_argument("--domains", default="language,reasoning,emotion,tom")
    specificity.add_argument("--localizer-methods", default="layer_unit_abs_t")
    specificity.add_argument("--k-values", default=None)
    specificity.add_argument("--n-random", type=int, default=0)
    specificity.add_argument("--random-control", choices=["target", "all"], default="target")
    specificity.add_argument("--choice-normalization", choices=["avg_logprob", "sum_logprob"], default="avg_logprob")
    specificity.add_argument("--score-metric", choices=["mean_margin", "accuracy"], default="mean_margin")
    specificity.add_argument("--max-eval-samples", type=int, default=100)
    specificity.add_argument("--max-length", type=int, default=1024)
    specificity.add_argument("--batch-size", type=int, default=None)
    specificity.add_argument("--seed", type=int, default=42)
    specificity.add_argument("--debug", action="store_true")
    specificity.add_argument("--random-init", action="store_true")
    specificity.set_defaults(func=benchmark_specificity_command)

    benchmark_steering = sub.add_parser("benchmark-steering")
    benchmark_steering.add_argument("--config", default="configs/default.yaml")
    benchmark_steering.add_argument("--hidden-states-dir", required=True)
    benchmark_steering.add_argument("--results-dir", required=True)
    benchmark_steering.add_argument("--output-dir", default=None)
    benchmark_steering.add_argument("--outputs-dir", default=None)
    benchmark_steering.add_argument("--domains", default="language,reasoning,emotion,tom")
    benchmark_steering.add_argument("--localizer-methods", default="layer_unit_abs_t")
    benchmark_steering.add_argument("--k-values", default=None)
    benchmark_steering.add_argument("--alphas", default="-1,0,1")
    benchmark_steering.add_argument("--choice-normalization", choices=["avg_logprob", "sum_logprob"], default="avg_logprob")
    benchmark_steering.add_argument("--score-metric", choices=["mean_margin", "accuracy"], default="mean_margin")
    benchmark_steering.add_argument("--max-eval-samples", type=int, default=100)
    benchmark_steering.add_argument("--max-length", type=int, default=1024)
    benchmark_steering.add_argument("--batch-size", type=int, default=None)
    benchmark_steering.add_argument("--normalize-direction", action="store_true")
    benchmark_steering.add_argument("--debug", action="store_true")
    benchmark_steering.add_argument("--random-init", action="store_true")
    benchmark_steering.set_defaults(func=benchmark_steering_command)

    organization = sub.add_parser(
        "organization",
        help="Compute post-validation organization metrics from cached hidden states and selected layer-unit substrates.",
    )
    organization.add_argument("--hidden-states-dir", required=True)
    organization.add_argument("--results-dir", required=True)
    organization.add_argument("--output-dir", default=None)
    organization.add_argument("--domains", default="language,reasoning,emotion,tom")
    organization.add_argument("--localizer-methods", default="layer_unit_abs_t")
    organization.add_argument(
        "--selected-k",
        default=None,
        help=(
            "Optional domain=k override for the substrate used in organization analysis, "
            "for example language=200,reasoning=200,emotion=100,tom=500. "
            "Requires exactly one localizer method."
        ),
    )
    organization.set_defaults(func=organization_command)

    organization_controls = sub.add_parser(
        "organization-controls",
        help="Compute label-shuffle and matched-random-substrate controls for organization metrics.",
    )
    organization_controls.add_argument("--hidden-states-dir", required=True)
    organization_controls.add_argument("--results-dir", required=True)
    organization_controls.add_argument("--output-dir", default=None)
    organization_controls.add_argument("--domains", default="language,reasoning,emotion,tom")
    organization_controls.add_argument("--localizer-methods", default="layer_unit_abs_t")
    organization_controls.add_argument(
        "--selected-k",
        required=True,
        help="Comma-separated domain=k pairs matching the organization analysis.",
    )
    organization_controls.add_argument(
        "--controls",
        default="label_shuffle,random_substrate",
        help="Comma-separated controls: label_shuffle,random_substrate.",
    )
    organization_controls.add_argument("--n-random", type=int, default=1000)
    organization_controls.add_argument("--seed", type=int, default=42)
    organization_controls.add_argument(
        "--n-per-domain",
        type=int,
        default=100,
        help="Samples per domain for RSA controls; use 0 for all available samples.",
    )
    organization_controls.set_defaults(func=organization_controls_command)

    competence = sub.add_parser("competence")
    competence.add_argument("--config", default="configs/default.yaml")
    competence.add_argument("--outputs-dir", default=None)
    competence.add_argument("--output", required=True)
    competence.add_argument("--domains", default="language,reasoning,emotion,tom")
    competence.add_argument("--sample-source", choices=["benchmark", "analysis"], default="benchmark")
    competence.add_argument("--scoring", choices=["forced-choice", "forced_choice", "generation"], default="forced-choice")
    competence.add_argument("--choice-normalization", choices=["avg_logprob", "sum_logprob"], default="avg_logprob")
    competence.add_argument("--max-samples", type=int, default=100)
    competence.add_argument("--max-length", type=int, default=1024)
    competence.add_argument("--max-new-tokens", type=int, default=16)
    competence.add_argument("--keep-examples", type=int, default=20)
    competence.add_argument("--batch-size", type=int, default=None)
    competence.add_argument("--debug", action="store_true")
    competence.add_argument("--random-init", action="store_true")
    competence.set_defaults(func=competence_command)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level.upper()), format="%(levelname)s %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
