from __future__ import annotations

from contextlib import AbstractContextManager
from pathlib import Path

import numpy as np
import torch

from brainlike_eval.data.loaders import CATEGORIES
from brainlike_eval.evaluation import evaluate_losses, one_vs_rest_probe_data
from brainlike_eval.io import ensure_dir, save_json
from brainlike_eval.phases.directions import leace_direction, mean_diff_direction, probe_direction
from brainlike_eval.phases.dissociation import analyze_cross_task_matrices
from brainlike_eval.phases.localization import selectivity_dim, selectivity_t
from brainlike_eval.phases.localization import is_layer_unit_method, layer_unit_scores, rank_layer_unit_scores


def transformer_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return model.gpt_neox.layers
    raise ValueError("Unsupported transformer layout")


class ResidualMeanAblation(AbstractContextManager):
    def __init__(
        self,
        model,
        dims: list[int],
        means_by_layer: dict[int, np.ndarray],
        *,
        layers: list[int] | None = None,
    ):
        self.model = model
        self.dims = torch.tensor(dims, dtype=torch.long)
        self.means_by_layer = means_by_layer
        self.layers = layers
        self.handles = []

    def __enter__(self):
        modules = transformer_layers(self.model)
        layers = self.layers or list(range(len(modules)))
        for layer in layers:
            self.handles.append(modules[layer].register_forward_hook(self._hook(layer)))
        return self

    def __exit__(self, exc_type, exc, tb):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        return False

    def _hook(self, layer: int):
        dims = self.dims
        means = torch.tensor(self.means_by_layer[layer], dtype=torch.float32)

        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            edited = hidden.clone()
            d = dims.to(hidden.device)
            m = means.to(hidden.device, dtype=hidden.dtype)
            edited[:, :, d] = m.view(1, 1, -1)
            return (edited,) + output[1:] if isinstance(output, tuple) else edited

        return hook


class LayerUnitMeanAblation(AbstractContextManager):
    def __init__(
        self,
        model,
        units: list[tuple[int, int]] | np.ndarray,
        means_by_layer: dict[int, dict[str, np.ndarray]],
    ):
        self.model = model
        self.units = normalize_layer_units(units)
        self.means_by_layer = means_by_layer
        self.handles = []

    def __enter__(self):
        modules = transformer_layers(self.model)
        for layer in sorted(self.means_by_layer):
            if layer < 0 or layer >= len(modules):
                raise ValueError(f"Layer-unit ablation requested invalid layer {layer}; model has {len(modules)} layers.")
            self.handles.append(modules[layer].register_forward_hook(self._hook(layer)))
        return self

    def __exit__(self, exc_type, exc, tb):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        return False

    def _hook(self, layer: int):
        payload = self.means_by_layer[layer]
        dims = torch.tensor(payload["dims"], dtype=torch.long)
        means = torch.tensor(payload["means"], dtype=torch.float32)

        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            edited = hidden.clone()
            d = dims.to(hidden.device)
            m = means.to(hidden.device, dtype=hidden.dtype)
            edited[:, :, d] = m.view(1, 1, -1)
            return (edited,) + output[1:] if isinstance(output, tuple) else edited

        return hook


class DistributedSteering(AbstractContextManager):
    def __init__(
        self,
        model,
        dims: list[int],
        vectors_by_layer: dict[int, np.ndarray],
        *,
        alpha: float,
        layers: list[int] | None = None,
    ):
        self.model = model
        self.dims = torch.tensor(dims, dtype=torch.long)
        self.vectors_by_layer = vectors_by_layer
        self.alpha = alpha
        self.layers = layers
        self.handles = []

    def __enter__(self):
        modules = transformer_layers(self.model)
        layers = self.layers or list(range(len(modules)))
        for layer in layers:
            self.handles.append(modules[layer].register_forward_hook(self._hook(layer)))
        return self

    def __exit__(self, exc_type, exc, tb):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        return False

    def _hook(self, layer: int):
        dims = self.dims
        vector = torch.tensor(self.vectors_by_layer[layer], dtype=torch.float32) * float(self.alpha)

        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            edited = hidden.clone()
            d = dims.to(hidden.device)
            v = vector.to(hidden.device, dtype=hidden.dtype)
            edited[:, :, d] = edited[:, :, d] + v.view(1, 1, -1)
            return (edited,) + output[1:] if isinstance(output, tuple) else edited

        return hook


class DirectionalAblation(AbstractContextManager):
    def __init__(self, model, directions_by_layer: dict[int, np.ndarray], *, layers: list[int] | None = None):
        self.model = model
        self.directions_by_layer = directions_by_layer
        self.layers = layers
        self.handles = []

    def __enter__(self):
        modules = transformer_layers(self.model)
        layers = self.layers or list(range(len(modules)))
        for layer in layers:
            self.handles.append(modules[layer].register_forward_hook(self._hook(layer)))
        return self

    def __exit__(self, exc_type, exc, tb):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        return False

    def _hook(self, layer: int):
        direction = torch.tensor(self.directions_by_layer[layer], dtype=torch.float32)

        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            d = direction.to(hidden.device)
            d = d / (d.norm() + 1e-12)
            projected = (hidden.float() * d).sum(dim=-1, keepdim=True) * d
            edited = hidden.float() - projected
            edited = edited.to(hidden.dtype)
            return (edited,) + output[1:] if isinstance(output, tuple) else edited

        return hook


class CAASteering(AbstractContextManager):
    def __init__(self, model, direction: np.ndarray, *, layer: int, alpha: float):
        self.model = model
        direction = torch.tensor(direction, dtype=torch.float32)
        self.direction = direction / (direction.norm() + 1e-12)
        self.layer = layer
        self.alpha = alpha
        self.handle = None

    def __enter__(self):
        self.handle = transformer_layers(self.model)[self.layer].register_forward_hook(self._hook)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None
        return False

    def _hook(self, _module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        direction = self.direction.to(hidden.device, dtype=hidden.dtype) * float(self.alpha)
        edited = hidden + direction.view(1, 1, -1)
        return (edited,) + output[1:] if isinstance(output, tuple) else edited


class CounterfactualPatch(AbstractContextManager):
    def __init__(self, model, patch_by_layer: dict[int, dict[str, np.ndarray | float]]):
        self.model = model
        self.patch_by_layer = patch_by_layer
        self.handles = []

    def __enter__(self):
        modules = transformer_layers(self.model)
        for layer in sorted(self.patch_by_layer):
            self.handles.append(modules[layer].register_forward_hook(self._hook(layer)))
        return self

    def __exit__(self, exc_type, exc, tb):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        return False

    def _hook(self, layer: int):
        direction = torch.tensor(self.patch_by_layer[layer]["direction"], dtype=torch.float32)
        control_projection = float(self.patch_by_layer[layer]["control_projection"])

        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            d = direction.to(hidden.device)
            d = d / (d.norm() + 1e-12)
            current = (hidden.float() * d).sum(dim=-1, keepdim=True)
            edited = hidden.float() + (control_projection - current) * d
            edited = edited.to(hidden.dtype)
            return (edited,) + output[1:] if isinstance(output, tuple) else edited

        return hook


def mean_values_by_layer(analysis_hs: dict[str, np.ndarray], dims: list[int]) -> dict[int, np.ndarray]:
    all_hs = np.concatenate(list(analysis_hs.values()), axis=0)
    return {layer: all_hs[:, layer, :].mean(axis=0)[dims] for layer in range(all_hs.shape[1])}


def normalize_layer_units(units: list[tuple[int, int]] | list[list[int]] | np.ndarray) -> list[tuple[int, int]]:
    arr = np.asarray(units, dtype=np.int64)
    if arr.size == 0:
        return []
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Layer-unit selections must have shape (n, 2), got {arr.shape}.")
    return [(int(layer), int(dim)) for layer, dim in arr]


def mean_values_by_layer_unit(analysis_hs: dict[str, np.ndarray], units: list[tuple[int, int]] | np.ndarray) -> dict[int, dict[str, np.ndarray]]:
    normalized = normalize_layer_units(units)
    if not normalized:
        return {}
    all_hs = np.concatenate(list(analysis_hs.values()), axis=0)
    n_layers = all_hs.shape[1]
    width = all_hs.shape[2]
    by_layer: dict[int, list[int]] = {}
    for layer, dim in normalized:
        if not 0 <= layer < n_layers:
            raise ValueError(f"Layer index {layer} out of range for hidden states with {n_layers} layers.")
        if not 0 <= dim < width:
            raise ValueError(f"Dim index {dim} out of range for hidden width {width}.")
        by_layer.setdefault(layer, []).append(dim)
    means = {}
    for layer, dims in by_layer.items():
        unique_dims = np.asarray(list(dict.fromkeys(dims)), dtype=np.int64)
        means[layer] = {
            "dims": unique_dims,
            "means": all_hs[:, layer, :].mean(axis=0)[unique_dims],
        }
    return means


def random_layer_units_like(
    units: list[tuple[int, int]] | np.ndarray,
    *,
    width: int,
    rng: np.random.RandomState,
    exclude_units: list[tuple[int, int]] | np.ndarray | None = None,
) -> list[tuple[int, int]]:
    normalized = normalize_layer_units(units)
    exclude_by_layer: dict[int, set[int]] = {}
    if exclude_units is not None:
        for layer, dim in normalize_layer_units(exclude_units):
            exclude_by_layer.setdefault(layer, set()).add(dim)
    by_layer: dict[int, int] = {}
    for layer, _dim in normalized:
        by_layer[layer] = by_layer.get(layer, 0) + 1
    random_units: list[tuple[int, int]] = []
    all_dims = np.arange(width, dtype=np.int64)
    for layer, count in sorted(by_layer.items()):
        excluded = exclude_by_layer.get(layer, set())
        if excluded:
            pool = np.asarray([dim for dim in all_dims if int(dim) not in excluded], dtype=np.int64)
        else:
            pool = all_dims
        if pool.size < count:
            pool = all_dims
        sampled = rng.choice(pool, count, replace=False)
        random_units.extend((int(layer), int(dim)) for dim in sampled)
    return random_units


def rank_dims(
    localizer_hs: dict[str, np.ndarray],
    domain: str,
    *,
    layer: int = -1,
    method: str = "t_test",
) -> tuple[np.ndarray, np.ndarray]:
    target = localizer_hs[f"{domain}_target"]
    control = localizer_hs[f"{domain}_control"]
    if method == "dim":
        scores = selectivity_dim(target, control, layer)
        order = np.argsort(np.abs(scores))[::-1]
    elif method == "t_test":
        scores = selectivity_t(target, control, layer)
        order = np.argsort(np.abs(scores))[::-1]
    elif method == "signed_t_test":
        scores = selectivity_t(target, control, layer)
        order = np.argsort(scores)[::-1]
    else:
        raise ValueError(f"Unsupported localizer method: {method}")
    return order, scores


def rank_layer_units(
    localizer_hs: dict[str, np.ndarray],
    domain: str,
    *,
    method: str,
) -> tuple[np.ndarray, np.ndarray]:
    target = localizer_hs[f"{domain}_target"]
    control = localizer_hs[f"{domain}_control"]
    scores = layer_unit_scores(target, control, method)
    return rank_layer_unit_scores(scores, method), scores


def rank_scores(scores: np.ndarray, *, method: str) -> np.ndarray:
    if method in {"t_test", "dim"}:
        return np.argsort(np.abs(scores))[::-1]
    if method == "signed_t_test":
        return np.argsort(scores)[::-1]
    raise ValueError(f"Unsupported localizer method: {method}")


def run_ablation_sweep(
    model,
    tokenizer,
    localizer_hs: dict[str, np.ndarray],
    analysis_hs: dict[str, np.ndarray],
    eval_texts: dict[str, list[str]],
    *,
    k_values: list[int],
    n_random: int = 5,
    max_length: int = 512,
    batch_size: int = 4,
    seed: int = 42,
    layer: int = -1,
    localizer_method: str = "t_test",
) -> dict:
    n_layers = next(iter(analysis_hs.values())).shape[1]
    width = next(iter(analysis_hs.values())).shape[2]
    max_units = n_layers * width if is_layer_unit_method(localizer_method) else width
    k_values = [k for k in k_values if 0 < k <= max_units]
    rng = np.random.RandomState(seed)
    baseline = evaluate_losses(model, tokenizer, eval_texts, max_length=max_length, batch_size=batch_size)
    results = {}
    for ablate_domain in CATEGORIES:
        if f"{ablate_domain}_target" not in localizer_hs:
            continue
        if is_layer_unit_method(localizer_method):
            order, _ = rank_layer_units(localizer_hs, ablate_domain, method=localizer_method)
        else:
            order, _ = rank_dims(localizer_hs, ablate_domain, layer=layer, method=localizer_method)
        ascending = order[::-1]
        domain_result = {"baseline": baseline, "sweep": {}, "localizer_method": localizer_method}
        for k in k_values:
            if is_layer_unit_method(localizer_method):
                specific_units = normalize_layer_units(order[:k])
                anti_units = normalize_layer_units(ascending[:k])
                means = mean_values_by_layer_unit(analysis_hs, specific_units)
                with LayerUnitMeanAblation(model, specific_units, means):
                    specific = evaluate_losses(model, tokenizer, eval_texts, max_length=max_length, batch_size=batch_size)
                anti_means = mean_values_by_layer_unit(analysis_hs, anti_units)
                with LayerUnitMeanAblation(model, anti_units, anti_means):
                    anti = evaluate_losses(model, tokenizer, eval_texts, max_length=max_length, batch_size=batch_size)
            else:
                specific_dims = order[:k].astype(int).tolist()
                anti_dims = ascending[:k].astype(int).tolist()
                means = mean_values_by_layer(analysis_hs, specific_dims)
                with ResidualMeanAblation(model, specific_dims, means):
                    specific = evaluate_losses(model, tokenizer, eval_texts, max_length=max_length, batch_size=batch_size)
                anti_means = mean_values_by_layer(analysis_hs, anti_dims)
                with ResidualMeanAblation(model, anti_dims, anti_means):
                    anti = evaluate_losses(model, tokenizer, eval_texts, max_length=max_length, batch_size=batch_size)
            random_runs = []
            for _ in range(n_random):
                if is_layer_unit_method(localizer_method):
                    random_units = random_layer_units_like(specific_units, width=width, rng=rng, exclude_units=specific_units)
                    random_means = mean_values_by_layer_unit(analysis_hs, random_units)
                    with LayerUnitMeanAblation(model, random_units, random_means):
                        random_runs.append(
                            evaluate_losses(model, tokenizer, eval_texts, max_length=max_length, batch_size=batch_size)
                        )
                else:
                    random_dims = rng.choice(width, k, replace=False).astype(int).tolist()
                    random_means = mean_values_by_layer(analysis_hs, random_dims)
                    with ResidualMeanAblation(model, random_dims, random_means):
                        random_runs.append(
                            evaluate_losses(model, tokenizer, eval_texts, max_length=max_length, batch_size=batch_size)
                        )
            domain_result["sweep"][str(k)] = {
                "k": k,
                "domain_specific": specific,
                "anti_selective": anti,
                "random_runs": random_runs,
            }
        results[ablate_domain] = domain_result
    return results


def run_layer_tracing(
    model,
    tokenizer,
    localizer_hs: dict[str, np.ndarray],
    analysis_hs: dict[str, np.ndarray],
    eval_texts: dict[str, list[str]],
    *,
    top_k_percent: float = 1.0,
    max_length: int = 512,
    batch_size: int = 4,
    localizer_method: str = "t_test",
) -> dict:
    n_layers = next(iter(analysis_hs.values())).shape[1]
    baseline = evaluate_losses(model, tokenizer, eval_texts, max_length=max_length, batch_size=batch_size)
    results = {"baseline": baseline}
    for domain in CATEGORIES:
        target = localizer_hs.get(f"{domain}_target")
        control = localizer_hs.get(f"{domain}_control")
        if target is None or control is None:
            continue
        layer_effects = {}
        for layer in range(n_layers):
            scores = selectivity_dim(target, control, layer) if localizer_method == "dim" else selectivity_t(target, control, layer)
            k = max(1, int(round(top_k_percent / 100.0 * scores.shape[0])))
            dims = rank_scores(scores, method=localizer_method)[:k].astype(int).tolist()
            means = mean_values_by_layer(analysis_hs, dims)
            with ResidualMeanAblation(model, dims, means, layers=[layer]):
                layer_effects[str(layer)] = evaluate_losses(
                    model,
                    tokenizer,
                    eval_texts,
                    max_length=max_length,
                    batch_size=batch_size,
                )
        results[domain] = {"layer_effects": layer_effects}
    return results


def run_steering(
    model,
    tokenizer,
    localizer_hs: dict[str, np.ndarray],
    neuron_sets: dict[str, list[int]],
    eval_texts: dict[str, list[str]],
    *,
    alphas: list[float],
    max_length: int = 512,
    batch_size: int = 4,
) -> dict:
    results = {}
    for domain, dims in neuron_sets.items():
        target = localizer_hs.get(f"{domain}_target")
        control = localizer_hs.get(f"{domain}_control")
        if target is None or control is None or not dims:
            continue
        vectors = {}
        for layer in range(target.shape[1]):
            diff = target[:, layer, :].mean(axis=0) - control[:, layer, :].mean(axis=0)
            vectors[layer] = diff[dims]
        alpha_results = {}
        for alpha in alphas:
            with DistributedSteering(model, dims, vectors, alpha=alpha):
                alpha_results[str(alpha)] = evaluate_losses(
                    model,
                    tokenizer,
                    eval_texts,
                    max_length=max_length,
                    batch_size=batch_size,
                )
        results[domain] = alpha_results
    return results


def run_probe_ablation(
    model,
    tokenizer,
    analysis_hs: dict[str, np.ndarray],
    neuron_sets: dict[str, list[int]],
    eval_texts: dict[str, list[str]],
    *,
    layer: int = -1,
    max_length: int = 512,
    batch_size: int = 4,
    seed: int = 42,
) -> dict:
    results = {}
    for domain in CATEGORIES:
        if domain not in analysis_hs:
            continue
        x, y = one_vs_rest_probe_data(analysis_hs, domain, layer=layer, seed=seed)
        direction, accuracy = probe_direction(x, y, seed=seed)
        selected = set(neuron_sets.get(domain, []))
        probe_top = set(np.argsort(np.abs(direction))[::-1][:len(selected)].astype(int).tolist()) if selected else set()
        iou = len(selected & probe_top) / len(selected | probe_top) if selected or probe_top else 0.0
        directions = {layer: direction for layer in range(next(iter(analysis_hs.values())).shape[1])}
        with DirectionalAblation(model, directions):
            effects = evaluate_losses(model, tokenizer, eval_texts, max_length=max_length, batch_size=batch_size)
        results[domain] = {
            "probe_accuracy": accuracy,
            "iou_with_ttest": iou,
            "probe_ablation_effects": effects,
        }
    return results


def run_directional_ablation(
    model,
    tokenizer,
    localizer_hs: dict[str, np.ndarray],
    eval_texts: dict[str, list[str]],
    *,
    method: str = "mean_diff",
    max_length: int = 512,
    batch_size: int = 4,
) -> dict:
    baseline = evaluate_losses(model, tokenizer, eval_texts, max_length=max_length, batch_size=batch_size)
    results = {"baseline": baseline, "method": method}
    direction_fn = leace_direction if method == "leace" else mean_diff_direction
    for domain in CATEGORIES:
        target = localizer_hs.get(f"{domain}_target")
        control = localizer_hs.get(f"{domain}_control")
        if target is None or control is None:
            continue
        directions = {
            layer: direction_fn(target[:, layer, :], control[:, layer, :])
            for layer in range(target.shape[1])
        }
        with DirectionalAblation(model, directions):
            results[domain] = evaluate_losses(model, tokenizer, eval_texts, max_length=max_length, batch_size=batch_size)
    return results


def run_caa_steering(
    model,
    tokenizer,
    localizer_hs: dict[str, np.ndarray],
    eval_texts: dict[str, list[str]],
    *,
    layer: int,
    alphas: list[float],
    max_length: int = 512,
    batch_size: int = 4,
) -> dict:
    results = {"layer": layer}
    for domain in CATEGORIES:
        target = localizer_hs.get(f"{domain}_target")
        control = localizer_hs.get(f"{domain}_control")
        if target is None or control is None:
            continue
        direction = mean_diff_direction(target[:, layer, :], control[:, layer, :])
        domain_results = {}
        for alpha in alphas:
            with CAASteering(model, direction, layer=layer, alpha=alpha):
                domain_results[str(alpha)] = evaluate_losses(
                    model,
                    tokenizer,
                    eval_texts,
                    max_length=max_length,
                    batch_size=batch_size,
                )
        results[domain] = domain_results
    return results


def run_counterfactual_patching(
    model,
    tokenizer,
    localizer_hs: dict[str, np.ndarray],
    eval_texts: dict[str, list[str]],
    *,
    max_length: int = 512,
    batch_size: int = 4,
) -> dict:
    baseline = evaluate_losses(model, tokenizer, eval_texts, max_length=max_length, batch_size=batch_size)
    results = {"baseline": baseline}
    for domain in CATEGORIES:
        target = localizer_hs.get(f"{domain}_target")
        control = localizer_hs.get(f"{domain}_control")
        if target is None or control is None:
            continue
        patch = {}
        for layer in range(target.shape[1]):
            direction = mean_diff_direction(target[:, layer, :], control[:, layer, :])
            control_mean = control[:, layer, :].mean(axis=0)
            patch[layer] = {
                "direction": direction,
                "control_projection": float(control_mean @ direction),
            }
        with CounterfactualPatch(model, patch):
            results[domain] = evaluate_losses(model, tokenizer, eval_texts, max_length=max_length, batch_size=batch_size)
    return results


def run_causal_suite(
    model,
    tokenizer,
    localizer_hs: dict[str, np.ndarray],
    analysis_hs: dict[str, np.ndarray],
    neuron_sets: dict[str, list[int]],
    eval_texts: dict[str, list[str]],
    output_dir: str | Path,
    *,
    experiments: list[str],
    k_values: list[int],
    n_random: int,
    max_length: int,
    batch_size: int,
    top_k_percent: float,
    alphas: list[float],
    seed: int = 42,
    localizer_method: str = "t_test",
) -> dict:
    output_dir = ensure_dir(output_dir)
    results = {"localizer_method": localizer_method}
    if "ablation" in experiments:
        exp1 = run_ablation_sweep(
            model,
            tokenizer,
            localizer_hs,
            analysis_hs,
            eval_texts,
            k_values=k_values,
            n_random=n_random,
            max_length=max_length,
            batch_size=batch_size,
            seed=seed,
            localizer_method=localizer_method,
        )
        results["ablation"] = exp1
        save_json(exp1, output_dir / "exp1_sweep.json")
        cross_task = analyze_cross_task_matrices(exp1, k_values=k_values)
        results["cross_task"] = cross_task
        save_json(cross_task, output_dir / "cross_task_matrix.json")
    if "layer_tracing" in experiments:
        layer = run_layer_tracing(
            model,
            tokenizer,
            localizer_hs,
            analysis_hs,
            eval_texts,
            top_k_percent=top_k_percent,
            max_length=max_length,
            batch_size=batch_size,
            localizer_method=localizer_method,
        )
        results["layer_tracing"] = layer
        save_json(layer, output_dir / "exp3_layer_tracing.json")
    if "steering" in experiments:
        steering = run_steering(
            model,
            tokenizer,
            localizer_hs,
            neuron_sets,
            eval_texts,
            alphas=alphas,
            max_length=max_length,
            batch_size=batch_size,
        )
        results["steering"] = steering
        save_json(steering, output_dir / "exp5_steering.json")
    if "probe" in experiments:
        probe = run_probe_ablation(
            model,
            tokenizer,
            analysis_hs,
            neuron_sets,
            eval_texts,
            max_length=max_length,
            batch_size=batch_size,
            seed=seed,
        )
        results["probe"] = probe
        save_json(probe, output_dir / "exp6_probe_ablation.json")
    if "directional" in experiments:
        for method in ("mean_diff", "leace"):
            directional = run_directional_ablation(
                model,
                tokenizer,
                localizer_hs,
                eval_texts,
                method=method,
                max_length=max_length,
                batch_size=batch_size,
            )
            results[f"directional_{method}"] = directional
            save_json(directional, output_dir / f"exp7_directional_{method}.json")
    if "caa" in experiments:
        caa = run_caa_steering(
            model,
            tokenizer,
            localizer_hs,
            eval_texts,
            layer=next(iter(localizer_hs.values())).shape[1] // 2,
            alphas=alphas,
            max_length=max_length,
            batch_size=batch_size,
        )
        results["caa"] = caa
        save_json(caa, output_dir / "exp7_caa_steering.json")
    if "counterfactual" in experiments:
        counterfactual = run_counterfactual_patching(
            model,
            tokenizer,
            localizer_hs,
            eval_texts,
            max_length=max_length,
            batch_size=batch_size,
        )
        results["counterfactual"] = counterfactual
        save_json(counterfactual, output_dir / "exp8_counterfactual.json")
    return results
