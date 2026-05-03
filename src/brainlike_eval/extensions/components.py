from __future__ import annotations

from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import ttest_ind

from brainlike_eval.data.loaders import CATEGORIES
from brainlike_eval.evaluation import evaluate_losses
from brainlike_eval.io import ensure_dir, save_json
from brainlike_eval.phases.causal import transformer_layers


COMPONENTS = ["residual", "attention_head", "attention_output", "mlp_gate", "mlp_intermediate"]


def extract_components(
    model,
    tokenizer,
    texts: list[str],
    *,
    components: list[str] | None = None,
    batch_size: int = 4,
    max_seq_length: int = 512,
) -> dict[str, dict[int, np.ndarray]]:
    components = components or COMPONENTS
    layers = transformer_layers(model)
    n_layers = len(layers)
    n_heads = int(getattr(model.config, "num_attention_heads", 0) or 0)
    hidden_size = int(getattr(model.config, "hidden_size", 0) or 0)
    head_dim = hidden_size // n_heads if n_heads else 0
    buffers: dict[str, dict[int, list[np.ndarray]]] = {
        component: {layer: [] for layer in range(n_layers)}
        for component in components
    }

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_seq_length,
        )
        device = next(model.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}
        last_positions = inputs["attention_mask"].sum(dim=1) - 1
        last_positions_list = [int(value) for value in last_positions.detach().cpu().tolist()]
        captured: dict[str, dict[int, torch.Tensor]] = {component: {} for component in components}
        handles = []
        for layer_idx, layer_module in enumerate(layers):
            if "residual" in components:
                handles.append(layer_module.register_forward_hook(
                    _capture_output(captured, "residual", layer_idx, last_positions_list)
                ))
            if "attention_head" in components and hasattr(layer_module.self_attn, "o_proj"):
                handles.append(
                    layer_module.self_attn.o_proj.register_forward_pre_hook(
                        _capture_input(captured, "attention_head", layer_idx, last_positions_list)
                    )
                )
            if "attention_output" in components:
                handles.append(
                    layer_module.self_attn.register_forward_hook(
                        _capture_output(captured, "attention_output", layer_idx, last_positions_list)
                    )
                )
            if "mlp_gate" in components and hasattr(layer_module.mlp, "gate_proj"):
                handles.append(
                    layer_module.mlp.gate_proj.register_forward_hook(
                        _capture_output(captured, "mlp_gate", layer_idx, last_positions_list)
                    )
                )
            if "mlp_intermediate" in components and hasattr(layer_module.mlp, "down_proj"):
                handles.append(
                    layer_module.mlp.down_proj.register_forward_pre_hook(
                        _capture_input(captured, "mlp_intermediate", layer_idx, last_positions_list)
                    )
                )
        with torch.no_grad():
            model(**inputs)
        for handle in handles:
            handle.remove()

        for component in components:
            for layer_idx, tensor in captured.get(component, {}).items():
                values = []
                for row_idx in range(tensor.shape[0]):
                    value = tensor[row_idx]
                    if component == "attention_head":
                        value = value.view(n_heads, head_dim)
                    values.append(value.float().cpu().numpy())
                buffers[component][layer_idx].append(np.stack(values, axis=0))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out: dict[str, dict[int, np.ndarray]] = {component: {} for component in components}
    for component in components:
        for layer_idx, chunks in buffers[component].items():
            if chunks:
                out[component][layer_idx] = np.concatenate(chunks, axis=0)
    return out


def _capture_output(
    captured: dict[str, dict[int, torch.Tensor]],
    component: str,
    layer_idx: int,
    last_positions: list[int],
):
    def hook(_module, _inputs, output):
        tensor = output[0] if isinstance(output, tuple) else output
        captured[component][layer_idx] = torch.stack(
            [tensor[row_idx, pos].detach().cpu() for row_idx, pos in enumerate(last_positions)],
            dim=0,
        )
    return hook


def _capture_input(
    captured: dict[str, dict[int, torch.Tensor]],
    component: str,
    layer_idx: int,
    last_positions: list[int],
):
    def hook(_module, inputs):
        tensor = inputs[0]
        captured[component][layer_idx] = torch.stack(
            [tensor[row_idx, pos].detach().cpu() for row_idx, pos in enumerate(last_positions)],
            dim=0,
        )
    return hook


def localize_component(
    target: dict[int, np.ndarray],
    control: dict[int, np.ndarray],
    *,
    component: str,
    k_percents: list[float],
) -> dict:
    is_head = component == "attention_head"
    ranking: list[tuple[int, int, float]] = []
    control_means: dict[int, np.ndarray] = {}
    per_layer = {}
    for layer in sorted(target):
        if layer not in control:
            continue
        t = target[layer].astype(np.float64)
        c = control[layer].astype(np.float64)
        control_means[layer] = c.mean(axis=0)
        if is_head:
            scores = []
            for head in range(t.shape[1]):
                t_values, _ = ttest_ind(t[:, head, :], c[:, head, :], axis=0, equal_var=False)
                score = float(np.linalg.norm(np.nan_to_num(t_values, nan=0.0, posinf=0.0, neginf=0.0)))
                scores.append(score)
                ranking.append((layer, head, score))
            per_layer[str(layer)] = {
                "n_units": int(t.shape[1]),
                "max_score": float(max(scores) if scores else 0.0),
                "mean_top1pct": float(np.mean(sorted(scores)[-max(1, int(0.01 * len(scores))):])) if scores else 0.0,
            }
        else:
            t_values, _ = ttest_ind(t, c, axis=0, equal_var=False)
            scores = np.abs(np.nan_to_num(t_values, nan=0.0, posinf=0.0, neginf=0.0))
            for unit, score in enumerate(scores):
                ranking.append((layer, unit, float(score)))
            top_n = max(1, int(0.01 * len(scores)))
            per_layer[str(layer)] = {
                "n_units": int(t.shape[1]),
                "max_score": float(scores.max()) if len(scores) else 0.0,
                "mean_top1pct": float(np.mean(np.sort(scores)[-top_n:])) if len(scores) else 0.0,
            }
    ranking.sort(key=lambda row: row[2], reverse=True)
    total_units = len(ranking)
    ablation_maps = {}
    for k_percent in k_percents:
        n_select = max(1, int(total_units * k_percent / 100.0))
        selected = ranking[:n_select]
        mapping: dict[str, list[int]] = {}
        for layer, unit, _score in selected:
            mapping.setdefault(str(layer), []).append(int(unit))
        ablation_maps[str(k_percent)] = mapping
    return {
        "component": component,
        "total_units": total_units,
        "global_ranking": [[int(layer), int(unit), float(score)] for layer, unit, score in ranking[:5000]],
        "ablation_maps": ablation_maps,
        "per_layer": per_layer,
        "control_means": control_means,
    }


class ComponentAblation(AbstractContextManager):
    def __init__(
        self,
        model,
        component: str,
        ablation_map: dict[str | int, list[int]],
        control_means: dict[str | int, Any],
    ):
        self.model = model
        self.component = component
        self.ablation_map = {int(layer): [int(unit) for unit in units] for layer, units in ablation_map.items()}
        self.control_means = {int(layer): np.asarray(value) for layer, value in control_means.items()}
        self.handles = []

    def __enter__(self):
        layers = transformer_layers(self.model)
        for layer_idx, units in self.ablation_map.items():
            if not units or layer_idx not in self.control_means:
                continue
            module = layers[layer_idx]
            units_tensor = torch.tensor(units, dtype=torch.long)
            means = torch.tensor(self.control_means[layer_idx], dtype=torch.float32)
            if self.component == "residual":
                self.handles.append(module.register_forward_hook(_residual_ablation(units_tensor, means)))
            elif self.component == "attention_output":
                self.handles.append(module.self_attn.register_forward_hook(_residual_ablation(units_tensor, means)))
            elif self.component == "attention_head":
                n_heads = self.model.config.num_attention_heads
                head_dim = self.model.config.hidden_size // n_heads
                self.handles.append(
                    module.self_attn.o_proj.register_forward_pre_hook(
                        _attention_head_ablation(units_tensor, means, n_heads, head_dim)
                    )
                )
            elif self.component == "mlp_gate":
                self.handles.append(module.mlp.gate_proj.register_forward_hook(_plain_output_ablation(units_tensor, means)))
            elif self.component == "mlp_intermediate":
                self.handles.append(module.mlp.down_proj.register_forward_pre_hook(_plain_input_ablation(units_tensor, means)))
            else:
                raise ValueError(f"Unknown component: {self.component}")
        return self

    def __exit__(self, exc_type, exc, tb):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        return False


def _residual_ablation(units: torch.Tensor, means: torch.Tensor):
    def hook(_module, _inputs, output):
        tensor = output[0] if isinstance(output, tuple) else output
        edited = tensor.clone()
        idx = units.to(tensor.device)
        edited[:, :, idx] = means[idx].to(tensor.device, dtype=tensor.dtype)
        return (edited,) + output[1:] if isinstance(output, tuple) else edited
    return hook


def _plain_output_ablation(units: torch.Tensor, means: torch.Tensor):
    def hook(_module, _inputs, output):
        edited = output.clone()
        idx = units.to(output.device)
        edited[:, :, idx] = means[idx].to(output.device, dtype=output.dtype)
        return edited
    return hook


def _plain_input_ablation(units: torch.Tensor, means: torch.Tensor):
    def hook(_module, inputs):
        tensor = inputs[0]
        edited = tensor.clone()
        idx = units.to(tensor.device)
        edited[:, :, idx] = means[idx].to(tensor.device, dtype=tensor.dtype)
        return (edited,) + inputs[1:]
    return hook


def _attention_head_ablation(units: torch.Tensor, means: torch.Tensor, n_heads: int, head_dim: int):
    def hook(_module, inputs):
        tensor = inputs[0]
        batch, seq, _ = tensor.shape
        edited = tensor.clone().view(batch, seq, n_heads, head_dim)
        for head in units.tolist():
            edited[:, :, head, :] = means[head].to(tensor.device, dtype=tensor.dtype)
        return (edited.view(batch, seq, n_heads * head_dim),) + inputs[1:]
    return hook


def run_component_localization(
    model,
    tokenizer,
    localizer_texts: dict[str, dict[str, list[str]]],
    *,
    components: list[str],
    k_percents: list[float],
    batch_size: int,
    max_seq_length: int,
) -> dict:
    results = {}
    for domain in CATEGORIES:
        texts = localizer_texts.get(domain)
        if not texts:
            continue
        target = extract_components(
            model,
            tokenizer,
            texts["target"],
            components=components,
            batch_size=batch_size,
            max_seq_length=max_seq_length,
        )
        control = extract_components(
            model,
            tokenizer,
            texts["control"],
            components=components,
            batch_size=batch_size,
            max_seq_length=max_seq_length,
        )
        domain_results = {}
        for component in components:
            if target.get(component) and control.get(component):
                domain_results[component] = localize_component(
                    target[component],
                    control[component],
                    component=component,
                    k_percents=k_percents,
                )
        results[domain] = domain_results
    return results


def run_component_ablation(
    model,
    tokenizer,
    localization: dict,
    eval_texts: dict[str, list[str]],
    *,
    components: list[str],
    k_percents: list[float],
    n_random: int,
    max_length: int,
    batch_size: int,
    seed: int = 42,
) -> dict:
    rng = np.random.RandomState(seed)
    baseline = evaluate_losses(model, tokenizer, eval_texts, max_length=max_length, batch_size=batch_size)
    results: dict = {"baseline": baseline, "components": components, "k_percents": k_percents, "n_random": n_random}
    for component in components:
        component_results = {}
        for domain in CATEGORIES:
            loc = localization.get(domain, {}).get(component)
            if not loc:
                continue
            domain_results = {}
            total_units = int(loc["total_units"])
            for k_percent in k_percents:
                key = str(k_percent)
                ablation_map = loc["ablation_maps"].get(key)
                if not ablation_map:
                    continue
                with ComponentAblation(model, component, ablation_map, loc["control_means"]):
                    specific = evaluate_losses(model, tokenizer, eval_texts, max_length=max_length, batch_size=batch_size)
                random_runs = []
                n_units = sum(len(units) for units in ablation_map.values())
                n_layers_used = max(1, len(ablation_map))
                units_per_layer = _units_per_layer(model, component)
                for _ in range(n_random):
                    random_map = _random_component_map(
                        rng,
                        n_layers=len(transformer_layers(model)),
                        units_per_layer=units_per_layer,
                        n_units=n_units,
                        n_layers_used=n_layers_used,
                    )
                    with ComponentAblation(model, component, random_map, loc["control_means"]):
                        random_runs.append(evaluate_losses(model, tokenizer, eval_texts, max_length=max_length, batch_size=batch_size))
                domain_results[key] = {
                    "k_percent": k_percent,
                    "n_units": n_units,
                    "total_units": total_units,
                    "specific": specific,
                    "random_runs": random_runs,
                }
            component_results[domain] = domain_results
        results[component] = component_results
    return results


def _units_per_layer(model, component: str) -> int:
    if component == "attention_head":
        return int(model.config.num_attention_heads)
    if component in ("mlp_gate", "mlp_intermediate"):
        return int(model.config.intermediate_size)
    return int(model.config.hidden_size)


def _random_component_map(
    rng: np.random.RandomState,
    *,
    n_layers: int,
    units_per_layer: int,
    n_units: int,
    n_layers_used: int,
) -> dict[str, list[int]]:
    layers = rng.choice(n_layers, min(n_layers_used, n_layers), replace=False)
    out: dict[str, list[int]] = {}
    remaining = n_units
    for index, layer in enumerate(layers):
        slots_left = len(layers) - index
        n_this = min(units_per_layer, max(1, remaining // slots_left))
        if index == len(layers) - 1:
            n_this = min(units_per_layer, remaining)
        out[str(int(layer))] = rng.choice(units_per_layer, n_this, replace=False).astype(int).tolist()
        remaining -= n_this
    return out


def save_component_localization(localization: dict, output_dir: str | Path) -> None:
    output_dir = ensure_dir(output_dir)
    json_ready = {}
    means = {}
    for domain, by_component in localization.items():
        json_ready[domain] = {}
        for component, payload in by_component.items():
            json_ready[domain][component] = {key: value for key, value in payload.items() if key != "control_means"}
            for layer, array in payload.get("control_means", {}).items():
                means[f"{domain}__{component}__{layer}"] = np.asarray(array)
    save_json(json_ready, output_dir / "component_localization.json")
    if means:
        np.savez_compressed(output_dir / "component_control_means.npz", **means)


def load_component_localization(output_dir: str | Path) -> dict:
    import json

    output_dir = Path(output_dir)
    localization = json.loads((output_dir / "component_localization.json").read_text(encoding="utf-8"))
    means_path = output_dir / "component_control_means.npz"
    if not means_path.exists():
        return localization
    means = np.load(means_path)
    for key in means:
        domain, component, layer = key.split("__")
        localization.setdefault(domain, {}).setdefault(component, {}).setdefault("control_means", {})[layer] = means[key]
    return localization


def run_component_suite(
    model,
    tokenizer,
    localizer_texts: dict[str, dict[str, list[str]]],
    eval_texts: dict[str, list[str]],
    output_dir: str | Path,
    *,
    components: list[str],
    k_percents: list[float],
    n_random: int,
    batch_size: int,
    max_seq_length: int,
    run_ablation: bool = True,
) -> dict:
    output_dir = ensure_dir(output_dir)
    localization = run_component_localization(
        model,
        tokenizer,
        localizer_texts,
        components=components,
        k_percents=k_percents,
        batch_size=batch_size,
        max_seq_length=max_seq_length,
    )
    save_component_localization(localization, output_dir)
    results = {"localization": {domain: list(by_component) for domain, by_component in localization.items()}}
    if run_ablation:
        ablation = run_component_ablation(
            model,
            tokenizer,
            localization,
            eval_texts,
            components=components,
            k_percents=k_percents,
            n_random=n_random,
            max_length=max_seq_length,
            batch_size=batch_size,
        )
        results["ablation"] = ablation
        save_json(ablation, output_dir / "component_ablation.json")
    return results
