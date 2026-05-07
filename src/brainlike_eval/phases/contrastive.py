from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from brainlike_eval.data.loaders import (
    CATEGORIES,
    load_envent_appraisal_localizer,
    load_goemotions_localizer,
    load_language_localizer,
    load_reasoning_localizer,
    load_tom_localizer,
)
from brainlike_eval.evaluation import average_loss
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


def run_contrastive_causal_validation(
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
    heldout_fraction: float = 0.5,
    max_eval_samples: int | None = None,
    seed: int = 42,
    debug: bool = False,
) -> dict:
    """Validate whether a localized subset damages target more than control stimuli.

    Standard phase-4 validation asks whether ablating a domain-localized subset
    increases that domain's analysis-set loss relative to random ablations. For
    localizer-style claims, especially language, the closer diagnostic is
    contrastive: does the same subset damage the localizer target condition more
    than the matched control condition? This function uses a held-out split of
    the localizer stimuli for that test and refuses shape/order mismatches.
    """

    domains = domains or CATEGORIES
    localizer_methods = localizer_methods or ["layer_unit_abs_t", "layer_unit_signed_t", "layer_unit_dim"]
    k_values = k_values or [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
    _validate_fraction(heldout_fraction)
    n_layers = next(iter(analysis_hs.values())).shape[1]
    width = next(iter(analysis_hs.values())).shape[2]
    k_values = [int(k) for k in k_values if 0 < int(k) <= n_layers * width]
    if not k_values:
        raise ValueError(f"No valid k values for hidden states with {n_layers} layers and width {width}.")

    localizer_samples = _load_requested_localizers(config, domains, debug=debug)
    out_dir = ensure_dir(output_dir)
    result: dict = {
        "validation": "contrastive_causal",
        "description": (
            "For each domain, select dimensions or layer-specific units from one "
            "split of the target/control localizer contrast, then ablate them while "
            "measuring held-out target loss increase minus held-out control loss "
            "increase. Positive values mean target stimuli are more affected than "
            "matched controls."
        ),
        "localizer_methods": localizer_methods,
        "k_values": k_values,
        "n_random": n_random,
        "heldout_fraction": heldout_fraction,
        "max_eval_samples": max_eval_samples,
        "seed": seed,
        "domains": {},
    }

    for domain in domains:
        if domain not in CATEGORIES:
            raise ValueError(f"Unsupported domain: {domain}")
        target_key = f"{domain}_target"
        control_key = f"{domain}_control"
        if target_key not in localizer_hs or control_key not in localizer_hs:
            raise KeyError(f"Missing localizer arrays for {domain}: {target_key}, {control_key}")
        if domain not in localizer_samples:
            raise KeyError(f"Missing localizer samples for {domain}")

        target_hs = localizer_hs[target_key]
        control_hs = localizer_hs[control_key]
        target_samples, control_samples = localizer_samples[domain]
        _check_sample_alignment(domain, "target", target_hs, target_samples)
        _check_sample_alignment(domain, "control", control_hs, control_samples)

        split = _split_localizer_indices(
            len(target_samples),
            len(control_samples),
            heldout_fraction=heldout_fraction,
            max_eval_samples=max_eval_samples,
            seed=seed + _stable_domain_offset(domain),
        )
        split_hs = dict(localizer_hs)
        split_hs[target_key] = target_hs[split["target_select_idx"]]
        split_hs[control_key] = control_hs[split["control_select_idx"]]
        target_eval_texts = [target_samples[idx].text for idx in split["target_eval_idx"]]
        control_eval_texts = [control_samples[idx].text for idx in split["control_eval_idx"]]
        target_baseline = average_loss(
            model,
            tokenizer,
            target_eval_texts,
            max_length=max_length,
            batch_size=batch_size,
        )
        control_baseline = average_loss(
            model,
            tokenizer,
            control_eval_texts,
            max_length=max_length,
            batch_size=batch_size,
        )

        domain_result: dict = {
            "split": {
                "target_select_n": len(split["target_select_idx"]),
                "target_eval_n": len(split["target_eval_idx"]),
                "control_select_n": len(split["control_select_idx"]),
                "control_eval_n": len(split["control_eval_idx"]),
            },
            "baseline": {
                "target_loss": target_baseline,
                "control_loss": control_baseline,
            },
            "methods": {},
        }
        for method in localizer_methods:
            if is_layer_unit_method(method):
                order, scores = rank_layer_units(split_hs, domain, method=method)
                max_k = order.shape[0]
            else:
                order, scores = rank_dims(split_hs, domain, layer=config["phase1"]["layer"], method=method)
                max_k = width
            method_result = {
                "score_summary": _score_summary(scores, method),
                "sweep": {},
            }
            for k in k_values:
                if k > max_k:
                    continue
                rng = np.random.RandomState(seed + 10_000 * _stable_domain_offset(domain) + k)
                if is_layer_unit_method(method):
                    units = normalize_layer_units(order[:k])
                    row = _contrastive_layer_unit_ablation_row(
                        model,
                        tokenizer,
                        analysis_hs,
                        target_eval_texts,
                        control_eval_texts,
                        target_baseline=target_baseline,
                        control_baseline=control_baseline,
                        units=units,
                        width=width,
                        n_random=n_random,
                        max_length=max_length,
                        batch_size=batch_size,
                        rng=rng,
                    )
                else:
                    dims = order[:k].astype(int).tolist()
                    row = _contrastive_ablation_row(
                        model,
                        tokenizer,
                        analysis_hs,
                        target_eval_texts,
                        control_eval_texts,
                        target_baseline=target_baseline,
                        control_baseline=control_baseline,
                        dims=dims,
                        width=width,
                        n_random=n_random,
                        max_length=max_length,
                        batch_size=batch_size,
                        rng=rng,
                    )
                row["k"] = k
                method_result["sweep"][str(k)] = row
            domain_result["methods"][method] = method_result
        result["domains"][domain] = domain_result

    save_json(result, out_dir / "contrastive_causal.json")
    _write_summary_csv(result, out_dir / "contrastive_causal_summary.csv")
    return result


def _contrastive_ablation_row(
    model,
    tokenizer,
    analysis_hs: dict[str, np.ndarray],
    target_texts: list[str],
    control_texts: list[str],
    *,
    target_baseline: float,
    control_baseline: float,
    dims: list[int],
    width: int,
    n_random: int,
    max_length: int,
    batch_size: int,
    rng: np.random.RandomState,
) -> dict:
    means = mean_values_by_layer(analysis_hs, dims)
    with ResidualMeanAblation(model, dims, means):
        target_loss = average_loss(model, tokenizer, target_texts, max_length=max_length, batch_size=batch_size)
        control_loss = average_loss(model, tokenizer, control_texts, max_length=max_length, batch_size=batch_size)
    target_delta = target_loss - target_baseline
    control_delta = control_loss - control_baseline
    contrast_effect = target_delta - control_delta

    random_runs = []
    random_contrasts = []
    for _ in range(n_random):
        random_dims = rng.choice(width, len(dims), replace=False).astype(int).tolist()
        random_means = mean_values_by_layer(analysis_hs, random_dims)
        with ResidualMeanAblation(model, random_dims, random_means):
            random_target_loss = average_loss(
                model,
                tokenizer,
                target_texts,
                max_length=max_length,
                batch_size=batch_size,
            )
            random_control_loss = average_loss(
                model,
                tokenizer,
                control_texts,
                max_length=max_length,
                batch_size=batch_size,
            )
        random_target_delta = random_target_loss - target_baseline
        random_control_delta = random_control_loss - control_baseline
        random_contrast = random_target_delta - random_control_delta
        random_contrasts.append(random_contrast)
        random_runs.append(
            {
                "target_loss": random_target_loss,
                "control_loss": random_control_loss,
                "target_delta": random_target_delta,
                "control_delta": random_control_delta,
                "contrast_effect": random_contrast,
            }
        )
    random_mean = float(np.mean(random_contrasts)) if random_contrasts else 0.0
    random_std = float(np.std(random_contrasts)) if random_contrasts else 0.0
    return {
        "target_loss": target_loss,
        "control_loss": control_loss,
        "target_delta": target_delta,
        "control_delta": control_delta,
        "contrast_effect": contrast_effect,
        "random_contrast_mean": random_mean,
        "random_contrast_std": random_std,
        "contrast_minus_random": contrast_effect - random_mean,
        "random_runs": random_runs,
    }


def _contrastive_layer_unit_ablation_row(
    model,
    tokenizer,
    analysis_hs: dict[str, np.ndarray],
    target_texts: list[str],
    control_texts: list[str],
    *,
    target_baseline: float,
    control_baseline: float,
    units: list[tuple[int, int]],
    width: int,
    n_random: int,
    max_length: int,
    batch_size: int,
    rng: np.random.RandomState,
) -> dict:
    means = mean_values_by_layer_unit(analysis_hs, units)
    with LayerUnitMeanAblation(model, units, means):
        target_loss = average_loss(model, tokenizer, target_texts, max_length=max_length, batch_size=batch_size)
        control_loss = average_loss(model, tokenizer, control_texts, max_length=max_length, batch_size=batch_size)
    target_delta = target_loss - target_baseline
    control_delta = control_loss - control_baseline
    contrast_effect = target_delta - control_delta

    random_runs = []
    random_contrasts = []
    for _ in range(n_random):
        random_units = random_layer_units_like(units, width=width, rng=rng, exclude_units=units)
        random_means = mean_values_by_layer_unit(analysis_hs, random_units)
        with LayerUnitMeanAblation(model, random_units, random_means):
            random_target_loss = average_loss(
                model,
                tokenizer,
                target_texts,
                max_length=max_length,
                batch_size=batch_size,
            )
            random_control_loss = average_loss(
                model,
                tokenizer,
                control_texts,
                max_length=max_length,
                batch_size=batch_size,
            )
        random_target_delta = random_target_loss - target_baseline
        random_control_delta = random_control_loss - control_baseline
        random_contrast = random_target_delta - random_control_delta
        random_contrasts.append(random_contrast)
        random_runs.append(
            {
                "target_loss": random_target_loss,
                "control_loss": random_control_loss,
                "target_delta": random_target_delta,
                "control_delta": random_control_delta,
                "contrast_effect": random_contrast,
            }
        )
    random_mean = float(np.mean(random_contrasts)) if random_contrasts else 0.0
    random_std = float(np.std(random_contrasts)) if random_contrasts else 0.0
    layer_counts: dict[str, int] = {}
    for layer, _dim in units:
        key = str(int(layer))
        layer_counts[key] = layer_counts.get(key, 0) + 1
    return {
        "target_loss": target_loss,
        "control_loss": control_loss,
        "target_delta": target_delta,
        "control_delta": control_delta,
        "contrast_effect": contrast_effect,
        "random_contrast_mean": random_mean,
        "random_contrast_std": random_std,
        "contrast_minus_random": contrast_effect - random_mean,
        "layer_unit_counts": layer_counts,
        "random_runs": random_runs,
    }


def _split_localizer_indices(
    target_n: int,
    control_n: int,
    *,
    heldout_fraction: float,
    max_eval_samples: int | None,
    seed: int,
) -> dict[str, np.ndarray]:
    rng = np.random.RandomState(seed)
    target_order = rng.permutation(target_n)
    control_order = rng.permutation(control_n)
    target_eval_n = _eval_count(target_n, heldout_fraction, max_eval_samples)
    control_eval_n = _eval_count(control_n, heldout_fraction, max_eval_samples)
    return {
        "target_eval_idx": np.sort(target_order[:target_eval_n]),
        "target_select_idx": np.sort(target_order[target_eval_n:]),
        "control_eval_idx": np.sort(control_order[:control_eval_n]),
        "control_select_idx": np.sort(control_order[control_eval_n:]),
    }


def _eval_count(n: int, heldout_fraction: float, max_eval_samples: int | None) -> int:
    if n < 2:
        raise ValueError(f"Need at least two samples for held-out contrastive validation, got {n}.")
    count = max(1, int(round(n * heldout_fraction)))
    count = min(count, n - 1)
    if max_eval_samples is not None:
        count = min(count, max_eval_samples)
    return count


def _validate_fraction(value: float) -> None:
    if not 0.0 < value < 1.0:
        raise ValueError(f"heldout_fraction must be between 0 and 1, got {value}")


def _check_sample_alignment(domain: str, side: str, array: np.ndarray, samples: list) -> None:
    if array.shape[0] != len(samples):
        raise ValueError(
            f"Localizer hidden-state/sample mismatch for {domain} {side}: "
            f"array has {array.shape[0]} rows but loader returned {len(samples)} samples. "
            "Refusing to continue because contrastive validation needs exact row alignment."
        )


def _score_summary(scores: np.ndarray, method: str) -> dict:
    flat = np.asarray(scores).reshape(-1)
    if method in {"signed_t_test", "layer_unit_abs_t", "layer_unit_signed_t"}:
        selected_scores = flat[np.argsort(flat)[::-1][: min(100, flat.shape[0])]]
    else:
        selected_scores = flat[np.argsort(np.abs(flat))[::-1][: min(100, flat.shape[0])]]
    return {
        "method": method,
        "score_shape": list(np.asarray(scores).shape),
        "mean": float(np.mean(flat)),
        "mean_abs": float(np.mean(np.abs(flat))),
        "max": float(np.max(flat)),
        "min": float(np.min(flat)),
        "top100_mean": float(np.mean(selected_scores)),
        "top100_mean_abs": float(np.mean(np.abs(selected_scores))),
        "top100_negative_count": int(np.sum(selected_scores < 0)),
    }


def _stable_domain_offset(domain: str) -> int:
    return CATEGORIES.index(domain) + 1


def _write_summary_csv(result: dict, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "domain",
                "method",
                "k",
                "target_delta",
                "control_delta",
                "contrast_effect",
                "random_contrast_mean",
                "contrast_minus_random",
                "target_eval_n",
                "control_eval_n",
            ],
        )
        writer.writeheader()
        for domain, domain_payload in result.get("domains", {}).items():
            split = domain_payload.get("split", {})
            for method, method_payload in domain_payload.get("methods", {}).items():
                for k, row in method_payload.get("sweep", {}).items():
                    writer.writerow(
                        {
                            "domain": domain,
                            "method": method,
                            "k": k,
                            "target_delta": row.get("target_delta"),
                            "control_delta": row.get("control_delta"),
                            "contrast_effect": row.get("contrast_effect"),
                            "random_contrast_mean": row.get("random_contrast_mean"),
                            "contrast_minus_random": row.get("contrast_minus_random"),
                            "target_eval_n": split.get("target_eval_n"),
                            "control_eval_n": split.get("control_eval_n"),
                        }
                    )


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
