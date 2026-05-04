from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np

from brainlike_eval.data.loaders import CATEGORIES
from brainlike_eval.io import ensure_dir, load_json, save_json
from brainlike_eval.phases.geometry import run_geometry


def build_validated_substrates(
    results_dir: str | Path,
    *,
    methods: tuple[str, ...] = ("t_test", "dim"),
    write: bool = True,
) -> dict:
    results_dir = Path(results_dir)
    phase1_path = results_dir / "phase1_localization.json"
    if not phase1_path.exists():
        raise FileNotFoundError(f"Missing phase1 localization: {phase1_path}")
    phase1 = load_json(phase1_path)
    out: dict = {
        "selection": {
            "criterion": "max_target_effect_above_random",
            "description": "For each model/domain/localizer, choose k* maximizing self_delta - random_delta.",
        },
        "methods": {},
        "cross_method_iou": {},
    }
    arrays: dict[str, np.ndarray] = {}

    for method in methods:
        causal_dir = _causal_dir(results_dir, method)
        exp1_path = causal_dir / "exp1_sweep.json"
        cross_path = causal_dir / "cross_task_matrix.json"
        if not exp1_path.exists():
            continue
        exp1 = load_json(exp1_path)
        cross = load_json(cross_path) if cross_path.exists() else {}
        method_payload = {"domains": {}, "pairwise_iou": {}}
        for domain in CATEGORIES:
            scores = _scores_for_method(phase1, method, domain)
            if scores is None:
                continue
            summary = _best_domain_summary(exp1, cross, domain)
            if not summary:
                continue
            selected = _top_dims(scores, int(summary["k"]))
            summary["n_dims"] = int(len(selected))
            summary["selected_dims"] = selected.astype(int).tolist()
            method_payload["domains"][domain] = summary
            prefix = f"{method}__{domain}"
            arrays[f"{prefix}__dims"] = selected.astype(np.int32)
            arrays[f"{prefix}__scores"] = scores[selected].astype(np.float32)
        method_payload["pairwise_iou"] = _pairwise_iou(
            {
                domain: payload["selected_dims"]
                for domain, payload in method_payload["domains"].items()
            }
        )
        out["methods"][method] = method_payload

    out["cross_method_iou"] = _cross_method_iou(out)
    if write:
        save_json(out, results_dir / "validated_substrates.json")
        if arrays:
            np.savez_compressed(results_dir / "validated_substrates.npz", **arrays)
    return out


def run_validated_geometry(
    analysis_hs: dict[str, np.ndarray],
    validated: dict,
    *,
    layer: int = -1,
) -> dict:
    out = {}
    for method, payload in validated.get("methods", {}).items():
        neuron_sets = validated_neuron_sets(validated, method)
        if neuron_sets:
            out[method] = run_geometry(analysis_hs, neuron_sets=neuron_sets, layer=layer)
    return out


def save_validated_geometry(geometry: dict, results_dir: str | Path) -> None:
    out_dir = ensure_dir(Path(results_dir) / "validated_geometry")
    for method, payload in geometry.items():
        save_json(payload, out_dir / f"{method}.json")


def validated_neuron_sets(validated: dict, method: str) -> dict[str, list[int]]:
    payload = validated.get("methods", {}).get(method, {})
    return {
        domain: row.get("selected_dims", [])
        for domain, row in payload.get("domains", {}).items()
        if row.get("selected_dims")
    }


def _causal_dir(results_dir: Path, method: str) -> Path:
    return results_dir / ("causal_validation" if method == "t_test" else f"causal_validation_{method}")


def _scores_for_method(phase1: dict, method: str, domain: str) -> np.ndarray | None:
    key = "t_values" if method == "t_test" else f"{method}_values"
    values = phase1.get(key, {}).get(domain)
    if values is None:
        return None
    return np.asarray(values, dtype=np.float64)


def _top_dims(scores: np.ndarray, k: int) -> np.ndarray:
    k = max(1, min(int(k), scores.shape[0]))
    return np.argsort(np.abs(scores))[::-1][:k]


def _best_domain_summary(exp1: dict, cross: dict, domain: str) -> dict | None:
    baseline = exp1.get(domain, {}).get("baseline", {}).get(domain, {}).get("loss")
    sweep = exp1.get(domain, {}).get("sweep", {})
    if baseline is None or not sweep:
        return None
    best: dict | None = None
    for k, row in sweep.items():
        self_loss = _loss(row.get("domain_specific", {}), domain)
        random_losses = [_loss(run, domain) for run in row.get("random_runs", [])]
        random_losses = [loss for loss in random_losses if loss is not None]
        if self_loss is None or not random_losses:
            continue
        random_mean = float(np.mean(random_losses))
        self_delta = float(self_loss - baseline)
        random_delta = float(random_mean - baseline)
        target_effect = float(self_delta - random_delta)
        candidate = {
            "k": int(k),
            "target_effect": target_effect,
            "self_delta": self_delta,
            "random_delta": random_delta,
            "baseline_loss": float(baseline),
            "random_loss": random_mean,
        }
        if best is None or target_effect > best["target_effect"]:
            best = candidate
    if best is None:
        return None
    matrix = cross.get("matrices", {}).get(str(best["k"]), {})
    best.update(
        {
            "ic": _optional_float(matrix.get("IC", {}).get(domain)),
            "ic_p": _optional_float(matrix.get("IC_pvalue_permutation", {}).get(domain)),
            "ic_ci95": matrix.get("IC_ci95", {}).get(domain),
            "sigma_self": _optional_float(matrix.get("sigma_matrix", {}).get(domain, {}).get(domain)),
            "specificity_score": _optional_float(matrix.get("specificity_score", {}).get(domain)),
        }
    )
    return best


def _loss(payload: dict, domain: str) -> float | None:
    row = payload.get(domain) if isinstance(payload, dict) else None
    if isinstance(row, dict) and row.get("loss") is not None:
        return float(row["loss"])
    if isinstance(row, (int, float)):
        return float(row)
    return None


def _optional_float(value: object) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _pairwise_iou(neuron_sets: dict[str, list[int]]) -> dict[str, float]:
    return {
        f"{a}_vs_{b}": _iou(neuron_sets[a], neuron_sets[b])
        for a, b in combinations(neuron_sets, 2)
    }


def _cross_method_iou(validated: dict) -> dict[str, float]:
    t_domains = validated.get("methods", {}).get("t_test", {}).get("domains", {})
    d_domains = validated.get("methods", {}).get("dim", {}).get("domains", {})
    return {
        domain: _iou(t_domains[domain].get("selected_dims", []), d_domains[domain].get("selected_dims", []))
        for domain in CATEGORIES
        if domain in t_domains and domain in d_domains
    }


def _iou(a: list[int], b: list[int]) -> float:
    sa = set(int(x) for x in a)
    sb = set(int(x) for x in b)
    union = sa | sb
    return float(len(sa & sb) / len(union)) if union else 0.0
