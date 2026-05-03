from __future__ import annotations

from itertools import combinations

import numpy as np


def compactness(hidden_states: np.ndarray, layer: int = -1) -> float:
    x = hidden_states[:, layer, :]
    centroid = x.mean(axis=0)
    x_norm = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-10)
    c_norm = centroid / (np.linalg.norm(centroid) + 1e-10)
    return float((x_norm @ c_norm).mean())


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    gx = x @ x.T
    gy = y @ y.T
    numerator = float(np.sum(gx * gy))
    denom = float(np.sqrt(np.sum(gx * gx) * np.sum(gy * gy)))
    return numerator / denom if denom > 1e-10 else 0.0


def pairwise_cka(hidden_states: dict[str, np.ndarray], layer: int = -1) -> dict[str, float]:
    out = {}
    for a, b in combinations(hidden_states, 2):
        xa = hidden_states[a][:, layer, :]
        xb = hidden_states[b][:, layer, :]
        n = min(len(xa), len(xb))
        out[f"{a}_vs_{b}"] = linear_cka(xa[:n], xb[:n])
    return out


def layerwise_cka(hidden_states: dict[str, np.ndarray]) -> dict[str, list[float]]:
    first = next(iter(hidden_states.values()))
    out = {}
    for a, b in combinations(hidden_states, 2):
        values = []
        for layer in range(first.shape[1]):
            xa = hidden_states[a][:, layer, :]
            xb = hidden_states[b][:, layer, :]
            n = min(len(xa), len(xb))
            values.append(linear_cka(xa[:n], xb[:n]))
        out[f"{a}_vs_{b}"] = values
    return out


def restricted_hidden_states(
    hidden_states: dict[str, np.ndarray],
    neuron_sets: dict[str, list[int]],
    layer: int = -1,
) -> dict[str, np.ndarray]:
    dims = sorted({dim for values in neuron_sets.values() for dim in values})
    return {
        category: hs[:, layer, :][:, dims][:, None, :]
        for category, hs in hidden_states.items()
        if category in neuron_sets
    }


def brain_prediction_matches(cka: dict[str, float]) -> dict[str, dict]:
    thresholds = {
        "orthogonal": 0.15,
        "separated": 0.15,
        "partial_overlap": 0.15,
    }
    specs = {
        "language_vs_reasoning": ("orthogonal", lambda x: x < thresholds["orthogonal"]),
        "language_vs_tom": ("partial_overlap", lambda x: x >= thresholds["partial_overlap"]),
        "reasoning_vs_tom": ("orthogonal", lambda x: x < thresholds["orthogonal"]),
        "language_vs_emotion": ("separated", lambda x: x < thresholds["separated"]),
        "reasoning_vs_emotion": ("separated", lambda x: x < thresholds["separated"]),
        "emotion_vs_tom": ("separated", lambda x: x < thresholds["separated"]),
    }
    out = {}
    for key, (predicted, predicate) in specs.items():
        value = cka.get(key) or cka.get("_vs_".join(reversed(key.split("_vs_"))))
        out[key] = {
            "predicted": predicted,
            "observed": value,
            "match": None if value is None else bool(predicate(value)),
        }
    return out


def run_geometry(hidden_states: dict[str, np.ndarray], neuron_sets: dict[str, list[int]] | None = None, layer: int = -1) -> dict:
    full_cka = pairwise_cka(hidden_states, layer=layer)
    out = {
        "compactness": {category: compactness(hs, layer=layer) for category, hs in hidden_states.items()},
        "pairwise_cka": full_cka,
        "brain_predictions_cka": brain_prediction_matches(full_cka),
        "layerwise_cka": layerwise_cka(hidden_states),
    }
    if neuron_sets:
        restricted = restricted_hidden_states(hidden_states, neuron_sets, layer=layer)
        restricted_cka = pairwise_cka(restricted, layer=0)
        out["restricted"] = {
            "n_dims": len({dim for dims in neuron_sets.values() for dim in dims}),
            "pairwise_cka": restricted_cka,
            "brain_predictions_cka": brain_prediction_matches(restricted_cka),
        }
    return out

