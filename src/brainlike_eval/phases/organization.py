from __future__ import annotations

import csv
import json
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
    benchmark_ablation_path: str | Path,
    output_dir: str | Path,
    *,
    domains: list[str],
    localizer_methods: list[str],
    skip_topology: bool = False,
    topology_threshold_percentile: float = 95,
    topology_random_graphs: int = 20,
) -> dict:
    """Compute organization metrics from causally selected layer-unit substrates.

    This is the post-validation organization layer. It deliberately reconstructs
    substrates from the same all-layer localizers and k values selected by
    benchmark-ablation validation, then computes the quantities used for the
    functional-organization story: layer profile, overlap, substrate geometry,
    domain separation, and coactivation topology.
    """
    benchmark_ablation_path = Path(benchmark_ablation_path)
    if not benchmark_ablation_path.exists():
        raise FileNotFoundError(f"Organization analysis requires benchmark-ablation output: {benchmark_ablation_path}")

    logging.info("organization: selecting substrates from %s", benchmark_ablation_path)
    payload = json.loads(benchmark_ablation_path.read_text(encoding="utf-8"))
    selections = _select_domain_substrates(payload, domains=domains, localizer_methods=localizer_methods)
    first = next(iter(analysis_hs.values()))
    n_layers = int(first.shape[1])

    substrates = {}
    unit_sets: dict[str, set[tuple[int, int]]] = {}
    unit_lists: dict[str, list[tuple[int, int]]] = {}
    for domain, selection in selections.items():
        logging.info("organization: ranking %s/%s k=%s", domain, selection["method"], selection["k"])
        order, scores = rank_layer_units(localizer_hs, domain, method=selection["method"])
        units = normalize_layer_units(order[: int(selection["k"])])
        unit_lists[domain] = units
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
    logging.info("organization: computing coactivation outputs over %d selected units", len(substrate_union))
    coactivation_payload = _coactivation_outputs(analysis_hs, unit_lists, domains)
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
    if skip_topology:
        topology = {"status": "skipped", "reason": "requested_by_user", "n_nodes": int(coactivation_payload["matrix"].shape[0])}
    else:
        logging.info(
            "organization: computing topology at p%s with %d random graphs",
            topology_threshold_percentile,
            topology_random_graphs,
        )
        topology = _topology_summary(
            coactivation_payload["matrix"],
            coactivation_payload["labels"],
            threshold_percentile=topology_threshold_percentile,
            n_random_graphs=topology_random_graphs,
        )
    result = {
        "analysis": "organization",
        "selection_source": str(benchmark_ablation_path),
        "domains": domains,
        "localizer_methods": localizer_methods,
        "substrates": substrates,
        "relations": relations,
        "geometry": geometry,
        "coactivation": coactivation_payload["summary"],
        "topology": topology,
    }

    out_dir = ensure_dir(output_dir)
    save_json(result, out_dir / "organization_analysis.json")
    _write_substrates_csv(substrates, out_dir / "organization_substrates.csv")
    _write_relations_csv(relations, out_dir / "organization_relations.csv")
    _write_topology_csv(topology, out_dir / "organization_topology.csv")
    return result


def _select_domain_substrates(
    payload: dict,
    *,
    domains: list[str],
    localizer_methods: list[str],
) -> dict[str, dict]:
    selections = {}
    for domain in domains:
        domain_payload = payload.get("domains", {}).get(domain)
        if not domain_payload:
            raise KeyError(f"Missing benchmark-ablation domain result for {domain!r}.")
        candidates = []
        for method in localizer_methods:
            method_payload = domain_payload.get("methods", {}).get(method)
            if not method_payload:
                continue
            for k, row in method_payload.get("sweep", {}).items():
                candidates.append(
                    {
                        "domain": domain,
                        "method": method,
                        "k": int(k),
                        "validated_effect": _float(row.get("validated_effect")),
                        "random_p_value": _float(row.get("random_p_value")),
                        "specific_drop": _float(row.get("specific_drop")),
                        "random_drop_mean": _float(row.get("random_drop_mean")),
                        "baseline_accuracy": _float(row.get("baseline_accuracy")),
                        "baseline_mean_margin": _float(row.get("baseline_mean_margin")),
                    }
                )
        if not candidates:
            raise KeyError(f"No benchmark-ablation candidates for {domain!r} using {localizer_methods}.")
        selections[domain] = max(
            candidates,
            key=lambda row: (
                row["validated_effect"],
                -row["random_p_value"],
                row["specific_drop"],
                -row["k"],
            ),
        )
    return selections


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


def _coactivation_outputs(
    analysis_hs: dict[str, np.ndarray],
    unit_lists: dict[str, list[tuple[int, int]]],
    domains: list[str],
) -> dict:
    matrices = []
    labels: list[tuple[str, int]] = []
    for domain in domains:
        units = unit_lists.get(domain, [])
        if not units:
            continue
        matrices.append(_layer_unit_matrix(np.concatenate([analysis_hs[d] for d in domains], axis=0), units))
        labels.extend((domain, idx) for idx in range(len(units)))
    if not matrices:
        return {
            "summary": {"n_nodes": 0, "within_mean_abs": None, "between_mean_abs": None, "within_between_ratio_abs": None},
            "matrix": np.zeros((0, 0), dtype=np.float32),
            "labels": [],
        }
    x = np.concatenate(matrices, axis=1).astype(np.float64, copy=False)
    x -= x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
    std[std < 1e-10] = 1.0
    x /= std
    corr = (x.T @ x) / max(1, x.shape[0] - 1)
    np.fill_diagonal(corr, 0.0)
    abs_corr = np.abs(corr)
    within = []
    between = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            (within if labels[i][0] == labels[j][0] else between).append(float(abs_corr[i, j]))
    within_mean = float(np.mean(within)) if within else None
    between_mean = float(np.mean(between)) if between else None
    ratio = None if within_mean is None or between_mean is None else within_mean / (between_mean + 1e-12)
    return {
        "summary": {
            "n_nodes": len(labels),
            "within_mean_abs": within_mean,
            "between_mean_abs": between_mean,
            "within_between_ratio_abs": ratio,
        },
        "matrix": corr.astype(np.float32, copy=False),
        "labels": labels,
    }


def _topology_summary(
    corr: np.ndarray,
    labels: list[tuple[str, int]],
    *,
    threshold_percentile: float,
    n_random_graphs: int,
) -> dict:
    if corr.shape[0] < 2:
        return {"status": "unavailable", "reason": "too_few_nodes", "n_nodes": int(corr.shape[0])}
    try:
        from brainlike_eval.phases.topology import modularity, small_world, sparse_graph
    except ImportError as exc:
        return {"status": "unavailable", "reason": f"missing_dependency:{exc.name}"}

    try:
        graph, threshold = sparse_graph(corr, threshold_percentile=threshold_percentile)
        return {
            "status": "ok",
            "threshold_percentile": float(threshold_percentile),
            "n_random_graphs": int(n_random_graphs),
            "graph_stats": {
                "n_nodes": graph.number_of_nodes(),
                "n_edges": graph.number_of_edges(),
                "threshold": float(threshold),
            },
            "modularity": modularity(graph, labels),
            "small_world": small_world(graph, n_random=n_random_graphs),
        }
    except Exception as exc:  # pragma: no cover - defensive around optional graph backends
        return {"status": "unavailable", "reason": f"topology_failed:{type(exc).__name__}", "message": str(exc)}


def _iou(a: set[tuple[int, int]], b: set[tuple[int, int]]) -> float:
    union = a | b
    return float(len(a & b) / len(union)) if union else 0.0


def _float(value) -> float:
    if value is None:
        return float("-inf")
    return float(value)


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


def _write_topology_csv(topology: dict, path: Path) -> None:
    fields = [
        "status",
        "n_nodes",
        "n_edges",
        "threshold",
        "modularity_Q",
        "n_communities",
        "nmi_with_task_labels",
        "small_world_sigma",
    ]
    graph_stats = topology.get("graph_stats", {})
    modularity = topology.get("modularity", {})
    small_world = topology.get("small_world", {})
    row = {
        "status": topology.get("status"),
        "n_nodes": graph_stats.get("n_nodes", topology.get("n_nodes")),
        "n_edges": graph_stats.get("n_edges"),
        "threshold": graph_stats.get("threshold"),
        "modularity_Q": modularity.get("modularity_Q"),
        "n_communities": modularity.get("n_communities"),
        "nmi_with_task_labels": modularity.get("nmi_with_task_labels"),
        "small_world_sigma": small_world.get("sigma"),
    }
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerow(row)
