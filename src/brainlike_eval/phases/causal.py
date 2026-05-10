from __future__ import annotations

from contextlib import AbstractContextManager

import numpy as np
import torch

from brainlike_eval.data.loaders import CATEGORIES
from brainlike_eval.evaluation import evaluate_losses
from brainlike_eval.phases.localization import is_layer_unit_method, layer_unit_scores, rank_layer_unit_scores


def transformer_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return model.gpt_neox.layers
    raise ValueError("Unsupported transformer layout")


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


class LayerUnitAdditiveSteering(AbstractContextManager):
    def __init__(
        self,
        model,
        units: list[tuple[int, int]] | np.ndarray,
        values_by_layer: dict[int, dict[str, np.ndarray]],
        *,
        alpha: float,
    ):
        self.model = model
        self.units = normalize_layer_units(units)
        self.values_by_layer = values_by_layer
        self.alpha = float(alpha)
        self.handles = []

    def __enter__(self):
        modules = transformer_layers(self.model)
        for layer in sorted(self.values_by_layer):
            if layer < 0 or layer >= len(modules):
                raise ValueError(f"Layer-unit steering requested invalid layer {layer}; model has {len(modules)} layers.")
            self.handles.append(modules[layer].register_forward_hook(self._hook(layer)))
        return self

    def __exit__(self, exc_type, exc, tb):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        return False

    def _hook(self, layer: int):
        payload = self.values_by_layer[layer]
        dims = torch.tensor(payload["dims"], dtype=torch.long)
        values = torch.tensor(payload["values"], dtype=torch.float32)

        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            edited = hidden.clone()
            d = dims.to(hidden.device)
            v = values.to(hidden.device, dtype=hidden.dtype)
            edited[:, :, d] = edited[:, :, d] + self.alpha * v.view(1, 1, -1)
            return (edited,) + output[1:] if isinstance(output, tuple) else edited

        return hook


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


def steering_values_by_layer_unit(
    localizer_hs: dict[str, np.ndarray],
    domain: str,
    units: list[tuple[int, int]] | np.ndarray,
    *,
    normalize: bool = False,
) -> dict[int, dict[str, np.ndarray]]:
    normalized = normalize_layer_units(units)
    if not normalized:
        return {}
    target_key = f"{domain}_target"
    control_key = f"{domain}_control"
    if target_key not in localizer_hs or control_key not in localizer_hs:
        raise KeyError(f"Missing localizer arrays for {domain}: {target_key}, {control_key}")
    target = localizer_hs[target_key]
    control = localizer_hs[control_key]
    if target.ndim != 3 or control.ndim != 3:
        raise ValueError(f"Expected localizer hidden states with shape (n, layers, width), got {target.shape} and {control.shape}.")
    if target.shape[1:] != control.shape[1:]:
        raise ValueError(f"Target/control hidden-state shapes differ for {domain}: {target.shape} vs {control.shape}.")
    n_layers = target.shape[1]
    width = target.shape[2]
    by_layer: dict[int, list[int]] = {}
    for layer, dim in normalized:
        if not 0 <= layer < n_layers:
            raise ValueError(f"Layer index {layer} out of range for hidden states with {n_layers} layers.")
        if not 0 <= dim < width:
            raise ValueError(f"Dim index {dim} out of range for hidden width {width}.")
        by_layer.setdefault(layer, []).append(dim)
    values = {}
    for layer, dims in by_layer.items():
        unique_dims = np.asarray(list(dict.fromkeys(dims)), dtype=np.int64)
        direction = target[:, layer, :].mean(axis=0) - control[:, layer, :].mean(axis=0)
        selected = np.asarray(direction[unique_dims], dtype=np.float32)
        if normalize:
            norm = float(np.linalg.norm(selected))
            if norm > 0:
                selected = selected / norm
        values[layer] = {
            "dims": unique_dims,
            "values": selected,
        }
    return values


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
    localizer_method: str = "t_test",
) -> dict:
    if not is_layer_unit_method(localizer_method):
        raise ValueError(
            "run_ablation_sweep only supports final all-layer layer-unit localizers: "
            "layer_unit_abs_t, layer_unit_signed_t, layer_unit_dim."
        )
    n_layers = next(iter(analysis_hs.values())).shape[1]
    width = next(iter(analysis_hs.values())).shape[2]
    max_units = n_layers * width
    k_values = [k for k in k_values if 0 < k <= max_units]
    rng = np.random.RandomState(seed)
    baseline = evaluate_losses(model, tokenizer, eval_texts, max_length=max_length, batch_size=batch_size)
    results = {}
    for ablate_domain in CATEGORIES:
        if f"{ablate_domain}_target" not in localizer_hs:
            continue
        order, _ = rank_layer_units(localizer_hs, ablate_domain, method=localizer_method)
        ascending = order[::-1]
        domain_result = {"baseline": baseline, "sweep": {}, "localizer_method": localizer_method}
        for k in k_values:
            specific_units = normalize_layer_units(order[:k])
            anti_units = normalize_layer_units(ascending[:k])
            means = mean_values_by_layer_unit(analysis_hs, specific_units)
            with LayerUnitMeanAblation(model, specific_units, means):
                specific = evaluate_losses(model, tokenizer, eval_texts, max_length=max_length, batch_size=batch_size)
            anti_means = mean_values_by_layer_unit(analysis_hs, anti_units)
            with LayerUnitMeanAblation(model, anti_units, anti_means):
                anti = evaluate_losses(model, tokenizer, eval_texts, max_length=max_length, batch_size=batch_size)
            random_runs = []
            for _ in range(n_random):
                random_units = random_layer_units_like(specific_units, width=width, rng=rng, exclude_units=specific_units)
                random_means = mean_values_by_layer_unit(analysis_hs, random_units)
                with LayerUnitMeanAblation(model, random_units, random_means):
                    random_runs.append(
                        evaluate_losses(model, tokenizer, eval_texts, max_length=max_length, batch_size=batch_size)
                    )
            row = {
                "k": k,
                "domain_specific": specific,
                "anti_selective": anti,
                "random_runs": random_runs,
            }
            layer_counts: dict[str, int] = {}
            for unit_layer, _dim in specific_units:
                key = str(int(unit_layer))
                layer_counts[key] = layer_counts.get(key, 0) + 1
            row["layer_unit_counts"] = layer_counts
            domain_result["sweep"][str(k)] = row
        results[ablate_domain] = domain_result
    return results
