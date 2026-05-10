from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from brainlike_eval.data.loaders import CATEGORIES
from brainlike_eval.io import ensure_dir, save_json
from brainlike_eval.phases.causal import run_ablation_sweep
from brainlike_eval.phases.localization import is_layer_unit_method
from brainlike_eval.phases.specificity import analyze_cross_task_matrices


def run_loss_ablation_validation(
    model,
    tokenizer,
    localizer_hs: dict[str, np.ndarray],
    analysis_hs: dict[str, np.ndarray],
    eval_texts: dict[str, list[str]],
    output_dir: str | Path,
    *,
    domains: list[str] | None = None,
    localizer_methods: list[str] | None = None,
    k_values: list[int] | None = None,
    n_random: int = 5,
    max_length: int = 512,
    batch_size: int = 4,
    seed: int = 42,
) -> dict:
    """Run final-lineage loss-based causal validation.

    This endpoint intentionally uses only all-layer layer-unit localizers. It
    reconstructs the substrate directly from hidden-state localizer arrays.
    Positive validated effects mean ablating localized layer-units increases
    self-domain analysis loss more than layer-matched random units.
    """

    domains = domains or CATEGORIES
    localizer_methods = localizer_methods or ["layer_unit_abs_t", "layer_unit_signed_t", "layer_unit_dim"]
    bad_methods = [method for method in localizer_methods if not is_layer_unit_method(method)]
    if bad_methods:
        raise ValueError(
            "loss-ablation only supports final all-layer layer-unit localizers: "
            + ", ".join(sorted(bad_methods))
        )
    k_values = k_values or [10, 50, 100, 200, 500]
    if n_random < 1:
        raise ValueError("loss-ablation validation requires --n-random >= 1.")

    eval_subset = {domain: eval_texts.get(domain, []) for domain in domains if eval_texts.get(domain)}
    if not eval_subset:
        raise ValueError("No evaluation texts found for requested domains.")

    out_dir = ensure_dir(output_dir)
    result: dict = {
        "validation": "loss_ablation",
        "description": (
            "For each domain, select all-layer layer-units from the localizer "
            "contrast, mean-ablate them, and measure self-domain analysis-loss "
            "increase relative to layer-matched random ablations."
        ),
        "localizer_methods": localizer_methods,
        "k_values": [int(k) for k in k_values],
        "n_random": int(n_random),
        "max_length": int(max_length),
        "seed": int(seed),
        "domains": {domain: {"methods": {}} for domain in domains},
        "methods": {},
    }

    for method in localizer_methods:
        ablation = run_ablation_sweep(
            model,
            tokenizer,
            localizer_hs,
            analysis_hs,
            eval_subset,
            k_values=[int(k) for k in k_values],
            n_random=n_random,
            max_length=max_length,
            batch_size=batch_size,
            seed=seed,
            localizer_method=method,
        )
        cross_task = analyze_cross_task_matrices(ablation, k_values=[int(k) for k in k_values])
        result["methods"][method] = {
            "ablation": ablation,
            "cross_task": cross_task,
        }
        for domain in domains:
            if domain not in ablation:
                continue
            method_result = {
                "baseline": _domain_loss_payload(ablation[domain].get("baseline", {}), domain),
                "sweep": {},
            }
            baseline = ablation[domain].get("baseline", {})
            for k, row in ablation[domain].get("sweep", {}).items():
                method_result["sweep"][str(k)] = _loss_row_payload(row, domain, baseline=baseline)
            result["domains"].setdefault(domain, {"methods": {}})
            result["domains"][domain]["methods"][method] = method_result

    save_json(result, out_dir / "loss_ablation.json")
    _write_summary_csv(result, out_dir / "loss_ablation_summary.csv")
    return result


def _loss_row_payload(row: dict, domain: str, *, baseline: dict) -> dict:
    baseline_loss = _domain_loss(baseline, domain)
    specific_loss = _domain_loss(row.get("domain_specific", {}), domain)
    anti_loss = _domain_loss(row.get("anti_selective", {}), domain)
    random_losses = [_domain_loss(run, domain) for run in row.get("random_runs", [])]
    random_losses = [loss for loss in random_losses if loss is not None]
    baseline_loss = 0.0 if baseline_loss is None else float(baseline_loss)
    specific_loss = 0.0 if specific_loss is None else float(specific_loss)
    anti_loss = None if anti_loss is None else float(anti_loss)
    specific_drop = specific_loss - baseline_loss
    random_drops = [float(loss) - baseline_loss for loss in random_losses]
    random_mean = float(np.mean(random_drops)) if random_drops else 0.0
    random_std = float(np.std(random_drops)) if random_drops else 0.0
    random_n = len(random_drops)
    random_p_value = (
        float((1 + sum(drop >= specific_drop for drop in random_drops)) / (random_n + 1))
        if random_n
        else 1.0
    )
    out = {
        "k": int(row.get("k", 0) or 0),
        "metric": "loss",
        "baseline_loss": baseline_loss,
        "specific_loss": specific_loss,
        "specific_drop": specific_drop,
        "anti_loss": anti_loss,
        "anti_drop": None if anti_loss is None else anti_loss - baseline_loss,
        "random_loss_mean": float(np.mean(random_losses)) if random_losses else 0.0,
        "random_drop_mean": random_mean,
        "random_drop_std": random_std,
        "random_n": random_n,
        "random_p_value": random_p_value,
        "validated_effect": specific_drop - random_mean,
        "random_runs": [
            {
                "loss": float(loss),
                "drop": float(drop),
            }
            for loss, drop in zip(random_losses, random_drops)
        ],
    }
    if "layer_unit_counts" in row:
        out["layer_unit_counts"] = row["layer_unit_counts"]
    return out


def _domain_loss_payload(payload: dict, domain: str) -> dict:
    loss = _domain_loss(payload, domain)
    return {"loss": None if loss is None else float(loss)}


def _domain_loss(payload: dict, domain: str) -> float | None:
    row = payload.get(domain) if isinstance(payload, dict) else None
    if isinstance(row, dict) and row.get("loss") is not None:
        return float(row["loss"])
    return None


def _write_summary_csv(result: dict, path: Path) -> None:
    fieldnames = [
        "domain",
        "method",
        "k",
        "metric",
        "baseline_loss",
        "specific_loss",
        "specific_drop",
        "anti_loss",
        "anti_drop",
        "random_loss_mean",
        "random_drop_mean",
        "random_drop_std",
        "random_n",
        "random_p_value",
        "validated_effect",
        "layer_unit_counts",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for domain, domain_result in result.get("domains", {}).items():
            for method, method_result in domain_result.get("methods", {}).items():
                for k, row in method_result.get("sweep", {}).items():
                    writer.writerow({
                        "domain": domain,
                        "method": method,
                        "k": k,
                        "metric": row.get("metric"),
                        "baseline_loss": row.get("baseline_loss"),
                        "specific_loss": row.get("specific_loss"),
                        "specific_drop": row.get("specific_drop"),
                        "anti_loss": row.get("anti_loss"),
                        "anti_drop": row.get("anti_drop"),
                        "random_loss_mean": row.get("random_loss_mean"),
                        "random_drop_mean": row.get("random_drop_mean"),
                        "random_drop_std": row.get("random_drop_std"),
                        "random_n": row.get("random_n"),
                        "random_p_value": row.get("random_p_value"),
                        "validated_effect": row.get("validated_effect"),
                        "layer_unit_counts": row.get("layer_unit_counts", {}),
                    })
