from __future__ import annotations

import csv
import logging
import math
from itertools import combinations
from pathlib import Path

import numpy as np

from brainlike_eval.io import ensure_dir, save_json
from brainlike_eval.phases.causal import normalize_layer_units, random_layer_units_like, rank_layer_units
from brainlike_eval.phases.geometry import linear_cka


def run_organization_analysis(
    localizer_hs: dict[str, np.ndarray],
    analysis_hs: dict[str, np.ndarray],
    output_dir: str | Path,
    *,
    domains: list[str],
    localizer_methods: list[str],
    selected_k: dict[str, int],
) -> dict:
    """Compute organization metrics from causally selected layer-unit substrates.

    This is the post-validation organization layer. It reconstructs substrates
    from the same all-layer localizers and selected k values, then computes the
    quantities used for the functional-organization story: layer profile,
    overlap, substrate geometry, and domain separation.
    """
    if len(localizer_methods) != 1:
        raise ValueError("organization analysis requires exactly one localizer method.")
    missing = [domain for domain in domains if domain not in selected_k]
    if missing:
        raise ValueError(f"selected_k is missing domains: {', '.join(missing)}")
    selections = {
        domain: {
            "domain": domain,
            "method": localizer_methods[0],
            "k": int(selected_k[domain]),
            "selection_source": "selected_k",
            "validated_effect": None,
            "random_p_value": None,
            "specific_drop": None,
            "random_drop_mean": None,
            "baseline_accuracy": None,
            "baseline_mean_margin": None,
        }
        for domain in domains
    }
    selection_source = {"type": "selected_k", "method": localizer_methods[0], "selected_k": selected_k}
    logging.info("organization: using explicit selected k values: %s", selected_k)
    first = next(iter(analysis_hs.values()))
    n_layers = int(first.shape[1])

    substrates = {}
    unit_sets: dict[str, set[tuple[int, int]]] = {}
    for domain, selection in selections.items():
        logging.info("organization: ranking %s/%s k=%s", domain, selection["method"], selection["k"])
        order, scores = rank_layer_units(localizer_hs, domain, method=selection["method"])
        units = normalize_layer_units(order[: int(selection["k"])])
        unit_sets[domain] = set(units)
        substrates[domain] = {
            **selection,
            "n_units": len(units),
            "score_mean": float(np.nanmean(scores)),
            "score_max": float(np.nanmax(scores)),
            **_layer_profile(units, n_layers=n_layers),
        }

    logging.info("organization: computing pairwise overlap and CKA")
    relations = []
    for a, b in combinations(domains, 2):
        units_a = unit_sets[a]
        units_b = unit_sets[b]
        union = sorted(units_a | units_b)
        full_cka = _domain_cka(analysis_hs[a], analysis_hs[b], units=None)
        substrate_cka = _domain_cka(analysis_hs[a], analysis_hs[b], units=union) if union else None
        relations.append(
            {
                "domain_a": a,
                "domain_b": b,
                "layer_unit_iou": _iou(units_a, units_b),
                "n_units_union": len(union),
                "n_units_intersection": len(units_a & units_b),
                "full_last_layer_cka": full_cka,
                "substrate_union_cka": substrate_cka,
                "peak_layer_gap": abs(int(substrates[a]["peak_layer"]) - int(substrates[b]["peak_layer"])),
                "mean_layer_gap": abs(float(substrates[a]["mean_layer"]) - float(substrates[b]["mean_layer"])),
            }
        )

    substrate_union = sorted(set().union(*unit_sets.values())) if unit_sets else []
    logging.info("organization: computing geometry summaries")
    geometry = {
        "full_layerwise_cka": _full_layerwise_cka(analysis_hs, domains),
        "full_last_layer_domain_rsa": _domain_separation_rsa(
            {domain: analysis_hs[domain][:, -1, :] for domain in domains},
            domains=domains,
            seed=42,
        ),
        "substrate_union_domain_rsa": _domain_separation_rsa(
            {domain: _layer_unit_matrix(analysis_hs[domain], substrate_union) for domain in domains},
            domains=domains,
            seed=42,
        ),
    }
    result = {
        "analysis": "organization",
        "selection_source": selection_source,
        "domains": domains,
        "localizer_methods": localizer_methods,
        "substrates": substrates,
        "relations": relations,
        "geometry": geometry,
    }

    out_dir = ensure_dir(output_dir)
    save_json(result, out_dir / "organization_analysis.json")
    _write_substrates_csv(substrates, out_dir / "organization_substrates.csv")
    _write_relations_csv(relations, out_dir / "organization_relations.csv")
    return result


def run_organization_controls(
    localizer_hs: dict[str, np.ndarray],
    analysis_hs: dict[str, np.ndarray],
    output_dir: str | Path,
    *,
    domains: list[str],
    localizer_methods: list[str],
    selected_k: dict[str, int],
    controls: list[str] | None = None,
    n_random: int = 1000,
    seed: int = 42,
    n_per_domain: int | None = 100,
) -> dict:
    """Compute null controls for organization metrics from cached hidden states.

    ``label_shuffle`` keeps the model representations fixed and permutes domain
    labels in the RSA readout. ``random_substrate`` keeps each domain's selected
    k and layer profile fixed, then samples matched random layer-units to test
    whether selected-space geometry and overlap are special to the localized
    substrate.
    """
    controls = controls or ["label_shuffle", "random_substrate"]
    allowed = {"label_shuffle", "random_substrate"}
    unknown = sorted(set(controls) - allowed)
    if unknown:
        raise ValueError(f"Unknown organization controls: {', '.join(unknown)}")
    if len(localizer_methods) != 1:
        raise ValueError("organization controls require exactly one localizer method.")
    missing = [domain for domain in domains if domain not in selected_k]
    if missing:
        raise ValueError(f"selected_k is missing domains: {', '.join(missing)}")

    method = localizer_methods[0]
    first = next(iter(analysis_hs.values()))
    width = int(first.shape[2])
    _, unit_sets = _selected_substrates(
        localizer_hs,
        analysis_hs,
        domains=domains,
        method=method,
        selected_k=selected_k,
    )
    selected_union = sorted(set().union(*unit_sets.values())) if unit_sets else []
    observed = _organization_control_observed(analysis_hs, domains, unit_sets, n_per_domain=n_per_domain, seed=seed)

    result: dict = {
        "analysis": "organization_controls",
        "domains": domains,
        "localizer_methods": localizer_methods,
        "selected_k": {domain: int(selected_k[domain]) for domain in domains},
        "controls": controls,
        "n_random": int(n_random),
        "seed": int(seed),
        "n_per_domain": None if n_per_domain is None else int(n_per_domain),
        "observed": observed,
        "control_summaries": [],
    }
    sample_rows: list[dict] = []

    if "label_shuffle" in controls:
        full = _domain_separation_rsa_null(
            {domain: analysis_hs[domain][:, -1, :] for domain in domains},
            domains=domains,
            n_per_domain=n_per_domain,
            seed=seed,
            n_permutations=n_random,
        )
        substrate = _domain_separation_rsa_null(
            {domain: _layer_unit_matrix(analysis_hs[domain], selected_union) for domain in domains},
            domains=domains,
            n_per_domain=n_per_domain,
            seed=seed,
            n_permutations=n_random,
        )
        result["label_shuffle"] = {"full_last_layer": full, "substrate_union": substrate}
        for scope, data in (("full_last_layer", full), ("substrate_union", substrate)):
            _append_null_summaries(
                result["control_summaries"],
                control="label_shuffle",
                scope=scope,
                null_result=data,
                metric_prefix="",
            )

    if "random_substrate" in controls:
        rng = np.random.RandomState(seed)
        metrics_by_name: dict[str, list[float]] = {}
        for sample_idx in range(int(n_random)):
            random_sets = {
                domain: set(
                    random_layer_units_like(
                        sorted(unit_sets[domain]),
                        width=width,
                        rng=rng,
                        exclude_units=selected_union,
                    )
                )
                for domain in domains
            }
            sample = _random_substrate_metrics(
                analysis_hs,
                domains,
                random_sets,
                n_per_domain=n_per_domain,
                seed=seed,
            )
            sample_rows.append({"control": "random_substrate", "sample": sample_idx, **sample})
            for metric, value in sample.items():
                if value is None or not np.isfinite(value):
                    continue
                metrics_by_name.setdefault(metric, []).append(float(value))
        summaries = {}
        for metric, values in sorted(metrics_by_name.items()):
            obs = observed.get(metric)
            summary = _summarize_null(values, observed=None if obs is None else float(obs))
            summaries[metric] = summary
            result["control_summaries"].append(
                {"control": "random_substrate", "scope": "matched_layer_units", "metric": metric, **summary}
            )
        result["random_substrate"] = {"summaries": summaries}

    out_dir = ensure_dir(output_dir)
    save_json(result, out_dir / "organization_controls.json")
    _write_controls_summary_csv(result["control_summaries"], out_dir / "organization_controls_summary.csv")
    if sample_rows:
        _write_controls_samples_csv(sample_rows, out_dir / "organization_controls_samples.csv")
    return result


def _selected_substrates(
    localizer_hs: dict[str, np.ndarray],
    analysis_hs: dict[str, np.ndarray],
    *,
    domains: list[str],
    method: str,
    selected_k: dict[str, int],
) -> tuple[dict[str, dict], dict[str, set[tuple[int, int]]]]:
    first = next(iter(analysis_hs.values()))
    n_layers = int(first.shape[1])
    substrates: dict[str, dict] = {}
    unit_sets: dict[str, set[tuple[int, int]]] = {}
    for domain in domains:
        logging.info("organization controls: ranking %s/%s k=%s", domain, method, selected_k[domain])
        order, scores = rank_layer_units(localizer_hs, domain, method=method)
        units = normalize_layer_units(order[: int(selected_k[domain])])
        unit_sets[domain] = set(units)
        substrates[domain] = {
            "domain": domain,
            "method": method,
            "k": int(selected_k[domain]),
            "n_units": len(units),
            "score_mean": float(np.nanmean(scores)),
            "score_max": float(np.nanmax(scores)),
            **_layer_profile(units, n_layers=n_layers),
        }
    return substrates, unit_sets


def _organization_control_observed(
    analysis_hs: dict[str, np.ndarray],
    domains: list[str],
    unit_sets: dict[str, set[tuple[int, int]]],
    *,
    n_per_domain: int | None,
    seed: int,
) -> dict:
    pair_metrics = _pairwise_unit_metrics(analysis_hs, domains, unit_sets)
    unit_union = sorted(set().union(*unit_sets.values())) if unit_sets else []
    full_rsa = _domain_separation_rsa(
        {domain: analysis_hs[domain][:, -1, :] for domain in domains},
        domains=domains,
        n_per_domain=n_per_domain,
        seed=seed,
    )
    substrate_rsa = _domain_separation_rsa(
        {domain: _layer_unit_matrix(analysis_hs[domain], unit_union) for domain in domains},
        domains=domains,
        n_per_domain=n_per_domain,
        seed=seed,
    )
    return {
        **pair_metrics,
        "full_last_layer_rsa_spearman": full_rsa.get("rsa_spearman"),
        "full_last_layer_between_minus_within": full_rsa.get("between_minus_within"),
        "substrate_union_rsa_spearman": substrate_rsa.get("rsa_spearman"),
        "substrate_union_between_minus_within": substrate_rsa.get("between_minus_within"),
    }


def _random_substrate_metrics(
    analysis_hs: dict[str, np.ndarray],
    domains: list[str],
    unit_sets: dict[str, set[tuple[int, int]]],
    *,
    n_per_domain: int | None,
    seed: int,
) -> dict:
    pair_metrics = _pairwise_unit_metrics(analysis_hs, domains, unit_sets)
    unit_union = sorted(set().union(*unit_sets.values())) if unit_sets else []
    substrate_rsa = _domain_separation_rsa(
        {domain: _layer_unit_matrix(analysis_hs[domain], unit_union) for domain in domains},
        domains=domains,
        n_per_domain=n_per_domain,
        seed=seed,
    )
    return {
        **pair_metrics,
        "substrate_union_rsa_spearman": substrate_rsa.get("rsa_spearman"),
        "substrate_union_between_minus_within": substrate_rsa.get("between_minus_within"),
    }


def _pairwise_unit_metrics(
    analysis_hs: dict[str, np.ndarray],
    domains: list[str],
    unit_sets: dict[str, set[tuple[int, int]]],
) -> dict:
    ious = []
    ckas = []
    for a, b in combinations(domains, 2):
        units_a = unit_sets[a]
        units_b = unit_sets[b]
        union = sorted(units_a | units_b)
        ious.append(_iou(units_a, units_b))
        if union:
            ckas.append(_domain_cka(analysis_hs[a], analysis_hs[b], units=union))
    return {
        "mean_layer_unit_iou": float(np.mean(ious)) if ious else None,
        "max_layer_unit_iou": float(np.max(ious)) if ious else None,
        "mean_substrate_union_cka": float(np.mean(ckas)) if ckas else None,
        "max_substrate_union_cka": float(np.max(ckas)) if ckas else None,
    }


def _layer_profile(units: list[tuple[int, int]], *, n_layers: int) -> dict:
    counts: dict[int, int] = {}
    for layer, _dim in units:
        counts[int(layer)] = counts.get(int(layer), 0) + 1
    total = sum(counts.values())
    if total == 0:
        return {
            "n_layers_total": n_layers,
            "n_layers_touched": 0,
            "peak_layer": -1,
            "peak_layer_fraction": 0.0,
            "mean_layer": math.nan,
            "layer_entropy": 0.0,
            "layer_counts": {},
        }
    peak_layer = max(counts, key=lambda layer: (counts[layer], -layer))
    probs = np.asarray([count / total for count in counts.values()], dtype=np.float64)
    entropy = float(-(probs * np.log(probs + 1e-12)).sum() / math.log(max(n_layers, 2)))
    return {
        "n_layers_total": n_layers,
        "n_layers_touched": len(counts),
        "peak_layer": int(peak_layer),
        "peak_layer_fraction": float(counts[peak_layer] / total),
        "mean_layer": float(sum(layer * count for layer, count in counts.items()) / total),
        "layer_entropy": entropy,
        "layer_counts": {str(layer): int(count) for layer, count in sorted(counts.items())},
    }


def _domain_cka(a: np.ndarray, b: np.ndarray, *, units: list[tuple[int, int]] | None) -> float:
    n = min(len(a), len(b))
    if units is None:
        return float(linear_cka(a[:n, -1, :], b[:n, -1, :]))
    xa = _layer_unit_matrix(a[:n], units)
    xb = _layer_unit_matrix(b[:n], units)
    return float(linear_cka(xa, xb))


def _layer_unit_matrix(hidden_states: np.ndarray, units: list[tuple[int, int]]) -> np.ndarray:
    if not units:
        return np.empty((hidden_states.shape[0], 0), dtype=np.float32)
    cols = [hidden_states[:, int(layer), int(dim)] for layer, dim in units]
    return np.stack(cols, axis=1).astype(np.float32, copy=False)


def _full_layerwise_cka(analysis_hs: dict[str, np.ndarray], domains: list[str]) -> dict[str, list[float]]:
    first = next(iter(analysis_hs.values()))
    out: dict[str, list[float]] = {}
    for a, b in combinations(domains, 2):
        values = []
        n = min(len(analysis_hs[a]), len(analysis_hs[b]))
        for layer in range(first.shape[1]):
            values.append(float(linear_cka(analysis_hs[a][:n, layer, :], analysis_hs[b][:n, layer, :])))
        out[f"{a}_vs_{b}"] = values
    return out


def _domain_separation_rsa(
    matrices: dict[str, np.ndarray],
    *,
    domains: list[str],
    n_per_domain: int | None = 100,
    seed: int = 42,
) -> dict:
    if not matrices:
        return {"status": "unavailable", "reason": "no_matrices"}
    if any(matrices[domain].shape[1] == 0 for domain in domains):
        return {"status": "unavailable", "reason": "empty_feature_space"}

    rng = np.random.RandomState(seed)
    available = {domain: int(matrices[domain].shape[0]) for domain in domains}
    n = min(available.values())
    if n_per_domain is not None:
        n = min(n, int(n_per_domain))
    if n < 2:
        return {"status": "unavailable", "reason": "too_few_samples", "sample_counts": available}

    xs = []
    labels = []
    for domain in domains:
        x = matrices[domain]
        idx = rng.choice(len(x), n, replace=False) if len(x) > n else np.arange(len(x))
        xs.append(x[idx])
        labels.extend([domain] * len(idx))

    x = np.concatenate(xs, axis=0).astype(np.float64, copy=False)
    x -= x.mean(axis=1, keepdims=True)
    row_std = x.std(axis=1, keepdims=True)
    row_std[row_std < 1e-10] = 1.0
    x /= row_std
    corr = (x @ x.T) / max(1, x.shape[1] - 1)
    corr = np.clip(corr, -1.0, 1.0)
    distance = 1.0 - corr

    labels_arr = np.asarray(labels)
    i, j = np.triu_indices(len(labels_arr), k=1)
    neural = distance[i, j]
    domain_separate = (labels_arr[i] != labels_arr[j]).astype(np.float64)
    within = neural[domain_separate == 0]
    between = neural[domain_separate == 1]
    return {
        "status": "ok",
        "n_samples": int(len(labels_arr)),
        "n_per_domain": int(n),
        "sample_counts": {domain: int(n) for domain in domains},
        "rsa_spearman": _spearman(neural, domain_separate),
        "within_mean_distance": float(within.mean()) if len(within) else None,
        "between_mean_distance": float(between.mean()) if len(between) else None,
        "between_minus_within": float(between.mean() - within.mean()) if len(within) and len(between) else None,
    }


def _domain_separation_rsa_null(
    matrices: dict[str, np.ndarray],
    *,
    domains: list[str],
    n_per_domain: int | None,
    seed: int,
    n_permutations: int,
) -> dict:
    vectors = _domain_rdm_vectors(matrices, domains=domains, n_per_domain=n_per_domain, seed=seed)
    if vectors["status"] != "ok":
        return vectors
    neural = vectors["neural"]
    labels_arr = vectors["labels"]
    i = vectors["i"]
    j = vectors["j"]
    domain_separate = (labels_arr[i] != labels_arr[j]).astype(np.float64)
    within = neural[domain_separate == 0]
    between = neural[domain_separate == 1]
    observed = {
        "rsa_spearman": _spearman(neural, domain_separate),
        "between_minus_within": float(between.mean() - within.mean()) if len(within) and len(between) else None,
    }

    rng = np.random.RandomState(seed + 1)
    null_rsa = []
    null_bmw = []
    for _ in range(int(n_permutations)):
        shuffled = labels_arr.copy()
        rng.shuffle(shuffled)
        shuffled_domain = (shuffled[i] != shuffled[j]).astype(np.float64)
        shuffled_within = neural[shuffled_domain == 0]
        shuffled_between = neural[shuffled_domain == 1]
        null_rsa.append(_spearman(neural, shuffled_domain))
        if len(shuffled_within) and len(shuffled_between):
            null_bmw.append(float(shuffled_between.mean() - shuffled_within.mean()))
    return {
        "status": "ok",
        "n_samples": int(len(labels_arr)),
        "n_per_domain": vectors["n_per_domain"],
        "sample_counts": vectors["sample_counts"],
        "n_permutations": int(n_permutations),
        "observed": observed,
        "null": {
            "rsa_spearman": _summarize_null(null_rsa, observed=observed["rsa_spearman"]),
            "between_minus_within": _summarize_null(null_bmw, observed=observed["between_minus_within"]),
        },
    }


def _domain_rdm_vectors(
    matrices: dict[str, np.ndarray],
    *,
    domains: list[str],
    n_per_domain: int | None,
    seed: int,
) -> dict:
    if not matrices:
        return {"status": "unavailable", "reason": "no_matrices"}
    if any(matrices[domain].shape[1] == 0 for domain in domains):
        return {"status": "unavailable", "reason": "empty_feature_space"}

    rng = np.random.RandomState(seed)
    available = {domain: int(matrices[domain].shape[0]) for domain in domains}
    n = min(available.values())
    if n_per_domain is not None:
        n = min(n, int(n_per_domain))
    if n < 2:
        return {"status": "unavailable", "reason": "too_few_samples", "sample_counts": available}

    xs = []
    labels = []
    for domain in domains:
        x = matrices[domain]
        idx = rng.choice(len(x), n, replace=False) if len(x) > n else np.arange(len(x))
        xs.append(x[idx])
        labels.extend([domain] * len(idx))

    x = np.concatenate(xs, axis=0).astype(np.float64, copy=False)
    x -= x.mean(axis=1, keepdims=True)
    row_std = x.std(axis=1, keepdims=True)
    row_std[row_std < 1e-10] = 1.0
    x /= row_std
    corr = (x @ x.T) / max(1, x.shape[1] - 1)
    corr = np.clip(corr, -1.0, 1.0)
    distance = 1.0 - corr
    labels_arr = np.asarray(labels)
    i, j = np.triu_indices(len(labels_arr), k=1)
    return {
        "status": "ok",
        "n_per_domain": int(n),
        "sample_counts": {domain: int(n) for domain in domains},
        "labels": labels_arr,
        "i": i,
        "j": j,
        "neural": distance[i, j],
    }


def _summarize_null(values: list[float], *, observed: float | None) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "observed": observed,
            "null_n": 0,
            "null_mean": None,
            "null_std": None,
            "null_p05": None,
            "null_p50": None,
            "null_p95": None,
            "p_greater_equal": None,
            "p_less_equal": None,
        }
    out = {
        "observed": observed,
        "null_n": int(arr.size),
        "null_mean": float(arr.mean()),
        "null_std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "null_p05": float(np.quantile(arr, 0.05)),
        "null_p50": float(np.quantile(arr, 0.50)),
        "null_p95": float(np.quantile(arr, 0.95)),
        "p_greater_equal": None,
        "p_less_equal": None,
    }
    if observed is not None and np.isfinite(observed):
        out["p_greater_equal"] = float((1 + np.sum(arr >= observed)) / (arr.size + 1))
        out["p_less_equal"] = float((1 + np.sum(arr <= observed)) / (arr.size + 1))
    return out


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ar = _rankdata(np.asarray(a, dtype=np.float64))
    br = _rankdata(np.asarray(b, dtype=np.float64))
    ar -= ar.mean()
    br -= br.mean()
    denom = float(np.linalg.norm(ar) * np.linalg.norm(br))
    return float((ar @ br) / denom) if denom > 1e-10 else 0.0


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    sorted_x = x[order]
    start = 0
    while start < len(x):
        end = start + 1
        while end < len(x) and sorted_x[end] == sorted_x[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1)
        start = end
    return ranks


def _iou(a: set[tuple[int, int]], b: set[tuple[int, int]]) -> float:
    union = a | b
    return float(len(a & b) / len(union)) if union else 0.0


def _append_null_summaries(
    rows: list[dict],
    *,
    control: str,
    scope: str,
    null_result: dict,
    metric_prefix: str,
) -> None:
    if null_result.get("status") != "ok":
        rows.append(
            {
                "control": control,
                "scope": scope,
                "metric": "status",
                "status": null_result.get("status"),
                "reason": null_result.get("reason"),
            }
        )
        return
    for metric, summary in null_result.get("null", {}).items():
        metric_name = f"{metric_prefix}_{metric}" if metric_prefix else metric
        rows.append(
            {
                "control": control,
                "scope": scope,
                "metric": metric_name,
                **summary,
            }
        )


def _write_substrates_csv(substrates: dict[str, dict], path: Path) -> None:
    fields = [
        "domain",
        "method",
        "k",
        "validated_effect",
        "random_p_value",
        "specific_drop",
        "random_drop_mean",
        "baseline_accuracy",
        "n_units",
        "n_layers_touched",
        "peak_layer",
        "peak_layer_fraction",
        "mean_layer",
        "layer_entropy",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for domain, row in substrates.items():
            writer.writerow({"domain": domain, **{field: row.get(field) for field in fields if field != "domain"}})


def _write_relations_csv(relations: list[dict], path: Path) -> None:
    fields = [
        "domain_a",
        "domain_b",
        "layer_unit_iou",
        "n_units_union",
        "n_units_intersection",
        "full_last_layer_cka",
        "substrate_union_cka",
        "peak_layer_gap",
        "mean_layer_gap",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in relations:
            writer.writerow({field: row.get(field) for field in fields})


def _write_controls_summary_csv(rows: list[dict], path: Path) -> None:
    fields = [
        "control",
        "scope",
        "metric",
        "observed",
        "null_n",
        "null_mean",
        "null_std",
        "null_p05",
        "null_p50",
        "null_p95",
        "p_greater_equal",
        "p_less_equal",
        "status",
        "reason",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def _write_controls_samples_csv(rows: list[dict], path: Path) -> None:
    fields = [
        "control",
        "sample",
        "mean_layer_unit_iou",
        "max_layer_unit_iou",
        "mean_substrate_union_cka",
        "max_substrate_union_cka",
        "substrate_union_rsa_spearman",
        "substrate_union_between_minus_within",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})
