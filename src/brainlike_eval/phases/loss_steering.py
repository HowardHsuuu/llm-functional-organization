from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from brainlike_eval.data.loaders import CATEGORIES
from brainlike_eval.evaluation import average_loss
from brainlike_eval.io import ensure_dir, save_json
from brainlike_eval.phases.causal import (
    LayerUnitAdditiveSteering,
    normalize_layer_units,
    rank_layer_units,
    steering_values_by_layer_unit,
)
from brainlike_eval.phases.contrastive import (
    _check_sample_alignment,
    _load_requested_localizers,
    _score_summary,
    _split_localizer_indices,
    _stable_domain_offset,
    _validate_fraction,
)
from brainlike_eval.phases.localization import is_layer_unit_method


def run_loss_steering_validation(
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
    max_length: int = 512,
    batch_size: int = 4,
    heldout_fraction: float = 0.5,
    max_eval_samples: int | None = None,
    seed: int = 42,
    normalize_direction: bool = False,
    debug: bool = False,
) -> dict:
    """Run additive steering on held-out target/control localizer contrasts.

    The selected substrate is the same final-lineage all-layer layer-unit set
    used by contrastive-ablation, loss-ablation, and benchmark-ablation validation. For each domain,
    method, and k, units are selected from one localizer split. A signed
    target-minus-control direction is estimated on those selected units and
    applied over an alpha sweep while measuring held-out target/control loss.
    """

    domains = domains or CATEGORIES
    localizer_methods = localizer_methods or ["layer_unit_abs_t", "layer_unit_signed_t", "layer_unit_dim"]
    bad_methods = [method for method in localizer_methods if not is_layer_unit_method(method)]
    if bad_methods:
        raise ValueError(
            "loss-steering only supports final all-layer layer-unit localizers. "
            f"Unsupported method(s): {', '.join(bad_methods)}."
        )
    k_values = k_values or [10, 20, 50, 100, 200, 500]
    alphas = alphas or [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]
    _validate_fraction(heldout_fraction)
    n_layers = next(iter(analysis_hs.values())).shape[1]
    width = next(iter(analysis_hs.values())).shape[2]
    k_values = [int(k) for k in k_values if 0 < int(k) <= n_layers * width]
    if not k_values:
        raise ValueError(f"No valid k values for hidden states with {n_layers} layers and width {width}.")

    localizer_samples = _load_requested_localizers(config, domains, debug=debug)
    out_dir = ensure_dir(output_dir)
    result: dict = {
        "validation": "loss_steering",
        "description": (
            "For each domain, select all-layer layer-units from one split of the "
            "target/control localizer contrast, estimate a target-minus-control "
            "direction on those selected units, and add alpha times that direction "
            "while measuring held-out target/control loss."
        ),
        "localizer_methods": localizer_methods,
        "k_values": k_values,
        "alphas": [float(alpha) for alpha in alphas],
        "heldout_fraction": heldout_fraction,
        "max_eval_samples": max_eval_samples,
        "normalize_direction": normalize_direction,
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
            order, scores = rank_layer_units(split_hs, domain, method=method)
            max_k = order.shape[0]
            method_result = {
                "score_summary": _score_summary(scores, method),
                "sweep": {},
            }
            for k in k_values:
                if k > max_k:
                    continue
                units = normalize_layer_units(order[:k])
                values_by_layer = steering_values_by_layer_unit(
                    split_hs,
                    domain,
                    units,
                    normalize=normalize_direction,
                )
                row = _steering_curve_row(
                    model,
                    tokenizer,
                    target_eval_texts,
                    control_eval_texts,
                    target_baseline=target_baseline,
                    control_baseline=control_baseline,
                    units=units,
                    values_by_layer=values_by_layer,
                    alphas=alphas,
                    max_length=max_length,
                    batch_size=batch_size,
                )
                row["k"] = k
                method_result["sweep"][str(k)] = row
            domain_result["methods"][method] = method_result
        result["domains"][domain] = domain_result

    save_json(result, out_dir / "loss_steering.json")
    _write_summary_csv(result, out_dir / "loss_steering_summary.csv")
    return result


def _steering_curve_row(
    model,
    tokenizer,
    target_texts: list[str],
    control_texts: list[str],
    *,
    target_baseline: float,
    control_baseline: float,
    units: list[tuple[int, int]],
    values_by_layer: dict[int, dict[str, np.ndarray]],
    alphas: list[float],
    max_length: int,
    batch_size: int,
) -> dict:
    curve = []
    for alpha in alphas:
        with LayerUnitAdditiveSteering(model, units, values_by_layer, alpha=float(alpha)):
            target_loss = average_loss(model, tokenizer, target_texts, max_length=max_length, batch_size=batch_size)
            control_loss = average_loss(model, tokenizer, control_texts, max_length=max_length, batch_size=batch_size)
        target_delta = target_loss - target_baseline
        control_delta = control_loss - control_baseline
        curve.append(
            {
                "alpha": float(alpha),
                "target_loss": target_loss,
                "control_loss": control_loss,
                "target_delta": target_delta,
                "control_delta": control_delta,
                "contrast_effect": target_delta - control_delta,
            }
        )

    zero_row = min(curve, key=lambda row: abs(float(row["alpha"])))
    min_alpha_row = min(curve, key=lambda row: float(row["alpha"]))
    max_alpha_row = max(curve, key=lambda row: float(row["alpha"]))
    layer_counts: dict[str, int] = {}
    for layer, _dim in units:
        key = str(int(layer))
        layer_counts[key] = layer_counts.get(key, 0) + 1
    endpoint_target_loss = 0.5 * (min_alpha_row["target_loss"] + max_alpha_row["target_loss"])
    endpoint_contrast = 0.5 * (min_alpha_row["contrast_effect"] + max_alpha_row["contrast_effect"])
    return {
        "curve": curve,
        "zero_alpha": float(zero_row["alpha"]),
        "target_u_shape_score": float(endpoint_target_loss - zero_row["target_loss"]),
        "contrast_endpoint_mean": float(endpoint_contrast),
        "layer_unit_counts": layer_counts,
    }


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
                "alpha",
                "target_loss",
                "control_loss",
                "target_delta",
                "control_delta",
                "contrast_effect",
                "target_u_shape_score",
                "target_eval_n",
                "control_eval_n",
            ],
        )
        writer.writeheader()
        for domain, domain_payload in result.get("domains", {}).items():
            split = domain_payload.get("split", {})
            for method, method_payload in domain_payload.get("methods", {}).items():
                for k, row in method_payload.get("sweep", {}).items():
                    for curve_row in row.get("curve", []):
                        writer.writerow(
                            {
                                "domain": domain,
                                "method": method,
                                "k": k,
                                "alpha": curve_row.get("alpha"),
                                "target_loss": curve_row.get("target_loss"),
                                "control_loss": curve_row.get("control_loss"),
                                "target_delta": curve_row.get("target_delta"),
                                "control_delta": curve_row.get("control_delta"),
                                "contrast_effect": curve_row.get("contrast_effect"),
                                "target_u_shape_score": row.get("target_u_shape_score"),
                                "target_eval_n": split.get("target_eval_n"),
                                "control_eval_n": split.get("control_eval_n"),
                            }
                        )
