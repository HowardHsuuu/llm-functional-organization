from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.stats import hypergeom

from brainlike_eval.data.loaders import CATEGORIES
from brainlike_eval.phases.connectivity import run_connectivity
from brainlike_eval.phases.geometry import linear_cka, pairwise_cka
from brainlike_eval.phases.localization import run_localization
from brainlike_eval.phases.topology import run_topology


def split_half_cka(
    analysis_hs: dict[str, np.ndarray],
    *,
    layer: int = -1,
    n_splits: int = 10,
    seed: int = 42,
) -> dict:
    rng = np.random.RandomState(seed)
    within = {}
    for domain, hs in analysis_hs.items():
        x = hs[:, layer, :]
        values = []
        for _ in range(n_splits):
            order = rng.permutation(len(x))
            half = len(order) // 2
            a = x[order[:half]]
            b = x[order[half:half * 2]]
            n = min(len(a), len(b))
            values.append(linear_cka(a[:n], b[:n]))
        within[domain] = {"mean": float(np.mean(values)), "std": float(np.std(values)), "values": values}
    between = pairwise_cka(analysis_hs, layer=layer)
    return {
        "within_domain": within,
        "between_domain": between,
        "summary": {
            "within_domain_mean": float(np.mean([v["mean"] for v in within.values()])),
            "between_domain_mean": float(np.mean(list(between.values()))) if between else 0.0,
        },
    }


def cka_permutation_test(
    analysis_hs: dict[str, np.ndarray],
    *,
    layer: int = -1,
    n_permutations: int = 200,
    max_n_per_group: int = 300,
    seed: int = 42,
) -> dict:
    rng = np.random.RandomState(seed)
    domains = [domain for domain in CATEGORIES if domain in analysis_hs]
    capped = {}
    for domain in domains:
        x = analysis_hs[domain][:, layer, :]
        if len(x) > max_n_per_group:
            x = x[rng.choice(len(x), max_n_per_group, replace=False)]
        capped[domain] = x
    observed = pairwise_cka({domain: hs[:, None, :] for domain, hs in capped.items()}, layer=0)
    observed_values = np.asarray(list(observed.values()), dtype=float)
    observed_spread = float(observed_values.max() - observed_values.min()) if len(observed_values) else 0.0

    all_hs = np.concatenate([capped[domain] for domain in domains], axis=0)
    sizes = [len(capped[domain]) for domain in domains]
    boundaries = np.cumsum([0] + sizes)
    null_spreads = []
    null_means = []
    for _ in range(n_permutations):
        order = rng.permutation(len(all_hs))
        values = []
        for i, j in combinations(range(len(domains)), 2):
            idx_i = order[boundaries[i]:boundaries[i + 1]]
            idx_j = order[boundaries[j]:boundaries[j + 1]]
            n = min(len(idx_i), len(idx_j))
            values.append(linear_cka(all_hs[idx_i[:n]], all_hs[idx_j[:n]]))
        null_spreads.append(max(values) - min(values))
        null_means.append(float(np.mean(values)))
    return {
        "observed": {
            "pairwise_cka": observed,
            "mean_cka": float(np.mean(observed_values)) if len(observed_values) else 0.0,
            "spread": observed_spread,
        },
        "null_distribution": {
            "mean_cka_mean": float(np.mean(null_means)),
            "mean_cka_std": float(np.std(null_means)),
            "spread_mean": float(np.mean(null_spreads)),
            "spread_std": float(np.std(null_spreads)),
        },
        "p_values": {
            "spread_larger_than_null": float(np.mean(np.asarray(null_spreads) >= observed_spread)),
        },
    }


def iou_chance_baseline(width: int, top_k_percent: float) -> dict:
    k = max(1, int(width * top_k_percent / 100.0))
    expected_intersection = k * k / width
    expected_union = 2 * k - expected_intersection
    p_no_overlap = hypergeom.pmf(0, width, k, k)
    intersection_99 = hypergeom.ppf(0.99, width, k, k)
    return {
        "D": width,
        "k": k,
        "top_k_percent": top_k_percent,
        "expected_intersection": float(expected_intersection),
        "expected_iou": float(expected_intersection / expected_union),
        "p_no_overlap": float(p_no_overlap),
        "iou_99th_percentile": float(intersection_99 / (2 * k - intersection_99)),
    }


def topk_sensitivity(
    localizer_hs: dict[str, np.ndarray],
    analysis_hs: dict[str, np.ndarray],
    *,
    top_k_percents: list[float],
    layer: int = -1,
) -> dict:
    out = {}
    for top_k in top_k_percents:
        loc = run_localization(localizer_hs, layer=layer, top_k_percent=top_k)
        cka = pairwise_cka(analysis_hs, layer=layer)
        out[str(top_k)] = {
            "top_k_percent": top_k,
            "dims_per_network": {d: len(loc.get("neuron_sets", {}).get(d, [])) for d in CATEGORIES},
            "max_iou": max(loc.get("pairwise_iou", {}).values()) if loc.get("pairwise_iou") else 0.0,
            "pairwise_cka": cka,
        }
    return out


def scale3_sensitivity(
    analysis_hs: dict[str, np.ndarray],
    neuron_sets: dict[str, list[int]],
    *,
    thresholds: list[float] | None = None,
    n_random_graphs: int = 50,
    layer: int = -1,
    normalize: str = "zscore",
) -> dict:
    thresholds = thresholds or [90, 95, 99]
    conn = run_connectivity(analysis_hs, neuron_sets, layer=layer, normalize=normalize)
    matrix = conn["connectivity_matrix"]
    labels = [tuple(label) for label in conn["neuron_labels"]]
    out = {}
    for threshold in thresholds:
        topo = run_topology(
            matrix,
            labels,
            threshold_percentile=threshold,
            n_random_graphs=n_random_graphs,
        )
        out[str(threshold)] = {
            "threshold_percentile": threshold,
            "n_edges": topo["graph_stats"]["n_edges"],
            "nmi": topo["modularity"]["nmi_with_task_labels"],
            "small_world_sigma": topo["small_world"].get("sigma"),
        }
    return out


def downsample_scale3(
    analysis_hs: dict[str, np.ndarray],
    neuron_sets: dict[str, list[int]],
    *,
    n_per_domain: int = 240,
    seed: int = 42,
    layer: int = -1,
) -> dict:
    rng = np.random.RandomState(seed)
    downsampled = {}
    for domain, hs in analysis_hs.items():
        if len(hs) > n_per_domain:
            downsampled[domain] = hs[rng.choice(len(hs), n_per_domain, replace=False)]
        else:
            downsampled[domain] = hs
    conn = run_connectivity(downsampled, neuron_sets, layer=layer)
    matrix = conn["connectivity_matrix"]
    labels = [tuple(label) for label in conn["neuron_labels"]]
    topo = run_topology(matrix, labels, threshold_percentile=95, n_random_graphs=50)
    return {
        "n_per_domain": n_per_domain,
        "within_between": conn["within_between"],
        "nmi": topo["modularity"]["nmi_with_task_labels"],
        "small_world_sigma": topo["small_world"].get("sigma"),
    }


def metric_comparison(analysis_hs: dict[str, np.ndarray], *, layer: int = -1) -> dict:
    x = {domain: hs[:, layer, :].astype(np.float64) for domain, hs in analysis_hs.items()}
    centroids = {domain: values.mean(axis=0) for domain, values in x.items()}
    centroid_cosines = {}
    for a, b in combinations(x, 2):
        centroid_cosines[f"{a}_vs_{b}"] = _cosine(centroids[a], centroids[b])
    return {
        "centroid_cosine": centroid_cosines,
        "cka": pairwise_cka(analysis_hs, layer=layer),
    }


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denom) if denom > 1e-12 else 0.0
