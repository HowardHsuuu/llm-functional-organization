from __future__ import annotations

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr


def _sample_balanced(
    hidden_states: dict[str, np.ndarray],
    *,
    layer: int,
    n_per_domain: int | None,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    rng = np.random.RandomState(seed)
    domains = sorted(hidden_states)
    available = {domain: hidden_states[domain].shape[0] for domain in domains}
    n = min(available.values())
    if n_per_domain is not None:
        n = min(n, int(n_per_domain))
    xs, labels = [], []
    for domain in domains:
        x = hidden_states[domain][:, layer, :]
        idx = rng.choice(len(x), n, replace=False) if len(x) > n else np.arange(len(x))
        xs.append(x[idx])
        labels.extend([domain] * len(idx))
    return np.concatenate(xs, axis=0), np.array(labels), {domain: n for domain in domains}


def _label_rdm(labels: np.ndarray) -> np.ndarray:
    i, j = np.triu_indices(len(labels), k=1)
    return (labels[i] != labels[j]).astype(np.float64)


def _distance_rdm(x: np.ndarray, distance: str) -> np.ndarray:
    x = x.astype(np.float64, copy=False)
    if distance == "correlation":
        std = x.std(axis=1, keepdims=True)
        std[std < 1e-10] = 1.0
        x = (x - x.mean(axis=1, keepdims=True)) / std
    return pdist(x, metric=distance)


def _rsa_for_layer(
    hidden_states: dict[str, np.ndarray],
    *,
    layer: int,
    n_per_domain: int | None,
    n_permutations: int,
    distance: str,
    seed: int,
) -> dict:
    x, labels, counts = _sample_balanced(
        hidden_states,
        layer=layer,
        n_per_domain=n_per_domain,
        seed=seed,
    )
    neural = _distance_rdm(x, distance)
    model = _label_rdm(labels)
    corr = float(spearmanr(neural, model).statistic)

    within = neural[model == 0]
    between = neural[model == 1]
    effect = float(between.mean() - within.mean())

    rng = np.random.RandomState(seed + 1)
    null = []
    for _ in range(n_permutations):
        shuffled = labels[rng.permutation(len(labels))]
        shuffled_model = _label_rdm(shuffled)
        null.append(float(spearmanr(neural, shuffled_model).statistic))
    null_arr = np.array(null, dtype=np.float64)
    p_value = float((1 + np.sum(null_arr >= corr)) / (len(null_arr) + 1)) if len(null_arr) else None

    return {
        "layer": int(layer),
        "n_samples": int(len(labels)),
        "sample_counts": counts,
        "distance": distance,
        "rsa_spearman": corr,
        "p_value_greater": p_value,
        "within_mean_distance": float(within.mean()),
        "between_mean_distance": float(between.mean()),
        "between_minus_within": effect,
        "n_permutations": int(n_permutations),
        "null_mean": float(null_arr.mean()) if len(null_arr) else None,
        "null_std": float(null_arr.std(ddof=1)) if len(null_arr) > 1 else None,
    }


def _rsa_corr_only(
    hidden_states: dict[str, np.ndarray],
    *,
    layer: int,
    n_per_domain: int | None,
    distance: str,
    seed: int,
) -> dict:
    x, labels, counts = _sample_balanced(
        hidden_states,
        layer=layer,
        n_per_domain=n_per_domain,
        seed=seed,
    )
    neural = _distance_rdm(x, distance)
    model = _label_rdm(labels)
    within = neural[model == 0]
    between = neural[model == 1]
    return {
        "layer": int(layer),
        "n_samples": int(len(labels)),
        "sample_counts": counts,
        "rsa_spearman": float(spearmanr(neural, model).statistic),
        "within_mean_distance": float(within.mean()),
        "between_mean_distance": float(between.mean()),
        "between_minus_within": float(between.mean() - within.mean()),
    }


def run_domain_rsa(
    hidden_states: dict[str, np.ndarray],
    *,
    layer: int = -1,
    n_per_domain: int | None = 250,
    n_permutations: int = 200,
    distance: str = "correlation",
    layerwise: bool = True,
    seed: int = 42,
) -> dict:
    first = next(iter(hidden_states.values()))
    target_layer = layer if layer >= 0 else first.shape[1] + layer
    out = {
        "target_layer": _rsa_for_layer(
            hidden_states,
            layer=target_layer,
            n_per_domain=n_per_domain,
            n_permutations=n_permutations,
            distance=distance,
            seed=seed,
        )
    }
    if layerwise:
        out["layerwise"] = [
            _rsa_corr_only(
                hidden_states,
                layer=idx,
                n_per_domain=n_per_domain,
                distance=distance,
                seed=seed,
            )
            for idx in range(first.shape[1])
        ]
    return out
