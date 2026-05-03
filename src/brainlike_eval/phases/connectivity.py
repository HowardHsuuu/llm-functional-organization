from __future__ import annotations

import numpy as np


def activation_matrix(
    hidden_states: dict[str, np.ndarray],
    neuron_sets: dict[str, list[int]],
    layer: int = -1,
) -> tuple[np.ndarray, list[tuple[str, int]]]:
    labels = []
    dims = []
    seen = set()
    for category, values in neuron_sets.items():
        for dim in values:
            if dim not in seen:
                labels.append((category, int(dim)))
                dims.append(int(dim))
                seen.add(dim)
    x = np.concatenate([hs[:, layer, :] for hs in hidden_states.values()], axis=0)
    return x[:, dims], labels


def correlation_matrix(x: np.ndarray, normalize: str = "zscore") -> np.ndarray:
    x = x.astype(np.float64, copy=True)
    if normalize == "zscore":
        std = x.std(axis=0, keepdims=True)
        std[std < 1e-10] = 1.0
        x = (x - x.mean(axis=0, keepdims=True)) / std
    w = (x.T @ x) / max(1, x.shape[0] - 1)
    np.fill_diagonal(w, 0.0)
    return w.astype(np.float32)


def within_between(w: np.ndarray, labels: list[tuple[str, int]]) -> dict:
    cats = [label[0] for label in labels]
    within, between = [], []
    abs_w = np.abs(w)
    for i in range(len(cats)):
        for j in range(i + 1, len(cats)):
            (within if cats[i] == cats[j] else between).append(abs_w[i, j])
    w_mean = float(np.mean(within)) if within else 0.0
    b_mean = float(np.mean(between)) if between else 0.0
    return {
        "within_mean_abs": w_mean,
        "between_mean_abs": b_mean,
        "ratio_abs": float(w_mean / (b_mean + 1e-10)),
        "n_within_pairs": len(within),
        "n_between_pairs": len(between),
    }


def run_connectivity(
    hidden_states: dict[str, np.ndarray],
    neuron_sets: dict[str, list[int]],
    layer: int = -1,
    normalize: str = "zscore",
) -> dict:
    x, labels = activation_matrix(hidden_states, neuron_sets, layer=layer)
    w = correlation_matrix(x, normalize=normalize)
    return {
        "connectivity_matrix": w,
        "neuron_labels": labels,
        "activation_matrix_shape": list(x.shape),
        "within_between": within_between(w, labels),
    }

