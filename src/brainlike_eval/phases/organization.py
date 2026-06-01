from __future__ import annotations

import csv
import logging
import math
from itertools import combinations
from pathlib import Path

import numpy as np

from brainlike_eval.io import ensure_dir, save_json
from brainlike_eval.phases.causal import normalize_layer_units, rank_layer_units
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

