#!/usr/bin/env python3
"""
Milestone-2 Scale-1 alternative: diff-in-means (DIM) localizer.

Two selection schemes for the same contrast data:

  1. DIM unit selection: rank dims by |μ_target − μ_control| at a chosen layer,
     take top-k. Directly comparable to t-test but without variance normalization.

  2. DIM direction: the full vector v = μ_target − μ_control. Used for
     Arditi-style directional ablation (project out) and CAA-style steering
     (add α·v̂).

This module also contains the interventions:
  - directional_ablation_hook: Arditi-style projection removal at all layers
  - caa_steering_hook: single-layer α·v̂ addition

Designed to plug into the same pipeline as the t-test localizer — produces
a neuron_sets-like dict that downstream Phase 3 / Phase 4 / causal validation
can consume identically.

Usage (inside run_everything.py after --only main_diff_in_means):

    from diff_in_means_localizer import dim_select, dim_direction
    neuron_sets_dim = {}
    dim_directions = {}
    for d in DOMAINS:
        T = localizer_hs[f"{d}_target"][:, -1, :].astype(np.float64)
        C = localizer_hs[f"{d}_control"][:, -1, :].astype(np.float64)
        sel = dim_select(T, C, k_pct=1.0)
        dim_directions[d] = dim_direction(T, C, normalize=True)
        neuron_sets_dim[d] = sel.tolist()

Then re-run Phase 3 / Phase 4 / causal validation with neuron_sets=neuron_sets_dim.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple

import torch


# ============================================================
# Selection: diff-in-means ranking
# ============================================================

def dim_select(target: np.ndarray, control: np.ndarray,
               k_pct: float = 1.0, k_count: Optional[int] = None,
               cast_f64: bool = True) -> np.ndarray:
    """
    Rank hidden dims by |μ_target - μ_control| and return top-k indices.

    target, control: (n, D) activation matrices at a single layer.
    k_pct: percent of D to keep (e.g., 1.0 = 1%).
    k_count: if given, overrides k_pct.
    cast_f64: cast to float64 before computing (safer for fp16 inputs).

    Returns: np.ndarray of dim indices (1D, sorted by descending |diff|).
    """
    if cast_f64:
        target = target.astype(np.float64)
        control = control.astype(np.float64)
    mu_t = target.mean(axis=0)
    mu_c = control.mean(axis=0)
    diff = mu_t - mu_c
    D = diff.shape[0]
    k = k_count if k_count is not None else max(1, int(np.round(k_pct / 100.0 * D)))
    top = np.argsort(np.abs(diff))[::-1][:k]
    return top


def dim_direction(target: np.ndarray, control: np.ndarray,
                  normalize: bool = True,
                  cast_f64: bool = True) -> np.ndarray:
    """
    The diff-in-means direction vector: v = μ_target - μ_control.

    Returns (D,) array. If normalize, unit-length.
    """
    if cast_f64:
        target = target.astype(np.float64)
        control = control.astype(np.float64)
    v = target.mean(axis=0) - control.mean(axis=0)
    if normalize:
        norm = np.linalg.norm(v)
        if norm > 1e-12:
            v = v / norm
    return v


# ============================================================
# Per-layer diff-in-means directions
# ============================================================

def per_layer_dim_directions(target_hs: np.ndarray, control_hs: np.ndarray,
                              normalize: bool = True) -> Dict[int, np.ndarray]:
    """
    target_hs, control_hs: (n, L, D).
    Returns {layer: (D,) unit vector}.
    """
    L = target_hs.shape[1]
    return {l: dim_direction(target_hs[:, l, :], control_hs[:, l, :], normalize=normalize)
            for l in range(L)}


# ============================================================
# Arditi-style directional ablation
# ============================================================

class DirectionalAblationHook:
    """
    Projects out a direction v at every residual-stream hidden-state output.

      a' = a - (a · v̂) v̂

    Registered on every transformer layer's output (as in AblationHook).

    Usage:
      hook = DirectionalAblationHook(model, direction=v, layers=range(n_layers))
      hook.attach()
      loss = compute_loss(model, texts)
      hook.detach()
    """
    def __init__(self, model, direction: np.ndarray,
                 layers: Optional[List[int]] = None, normalize: bool = True,
                 dtype: Optional[torch.dtype] = None):
        v = torch.tensor(direction, dtype=dtype or torch.float32)
        if normalize:
            v = v / (v.norm() + 1e-12)
        self.v = v                    # (D,)
        self.model = model
        self.layers = layers
        self.handles: List = []

    def _get_layers(self):
        """Find transformer blocks for common architectures."""
        for path in [lambda m: m.model.layers,
                     lambda m: m.transformer.h,
                     lambda m: m.gpt_neox.layers,
                     lambda m: m.layers]:
            try:
                ls = path(self.model)
                return ls
            except (AttributeError, TypeError):
                continue
        raise RuntimeError("Cannot find transformer layers")

    def attach(self):
        layers = self._get_layers()
        target_idx = self.layers if self.layers is not None else range(len(layers))

        def make_hook():
            v = self.v
            def hook(module, inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                # hs: (B, T, D)
                v_ = v.to(hs.device).to(hs.dtype)
                # projection: (hs · v) v
                proj = (hs @ v_).unsqueeze(-1) * v_
                hs2 = hs - proj
                if isinstance(out, tuple):
                    return (hs2,) + out[1:]
                return hs2
            return hook

        for i in target_idx:
            h = layers[i].register_forward_hook(make_hook())
            self.handles.append(h)

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []


# ============================================================
# CAA-style single-layer steering
# ============================================================

class CAASteeringHook:
    """
    Add α·v̂ to the residual stream at a single layer's output.

    Note: this is a convenience hook for per-layer steering. It differs from
    the "distributed steering on selected dims" hook already in run_everything.py
    (Exp 5) in three ways:
      - full direction in R^D, not just selected dims
      - applied at ONE layer (CAA default), not every layer
      - applied at every token position after the prompt (caller's responsibility
        to choose eval setup)

    Usage:
      hook = CAASteeringHook(model, direction=v, layer=15, alpha=1.0)
      hook.attach()
      loss = compute_loss(model, texts)
      hook.detach()
    """
    def __init__(self, model, direction: np.ndarray, layer: int, alpha: float = 1.0,
                 normalize: bool = True, dtype: Optional[torch.dtype] = None):
        v = torch.tensor(direction, dtype=dtype or torch.float32)
        if normalize:
            v = v / (v.norm() + 1e-12)
        self.v = v
        self.layer = layer
        self.alpha = alpha
        self.model = model
        self.handles: List = []

    def _get_layers(self):
        for path in [lambda m: m.model.layers,
                     lambda m: m.transformer.h,
                     lambda m: m.gpt_neox.layers,
                     lambda m: m.layers]:
            try:
                return path(self.model)
            except (AttributeError, TypeError):
                continue
        raise RuntimeError("Cannot find transformer layers")

    def attach(self):
        layers = self._get_layers()

        v = self.v; alpha = self.alpha
        def hook(module, inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            v_ = v.to(hs.device).to(hs.dtype) * alpha
            hs2 = hs + v_
            if isinstance(out, tuple):
                return (hs2,) + out[1:]
            return hs2

        h = layers[self.layer].register_forward_hook(hook)
        self.handles.append(h)

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []


# ============================================================
# Self-test
# ============================================================

if __name__ == "__main__":
    # smoke test: selection should pick the dim that differs most
    np.random.seed(0)
    T = np.random.randn(100, 50)
    C = np.random.randn(100, 50)
    # make dim 7 strongly target-preferring, dim 23 strongly control-preferring
    T[:, 7] += 5.0
    C[:, 23] += 5.0
    sel = dim_select(T, C, k_count=5)
    print(f"Top-5 selected (expect 7 and 23 in the set): {sorted(sel)}")
    assert 7 in sel and 23 in sel, "DIM selection failed"

    v = dim_direction(T, C, normalize=False)
    print(f"direction[7] = {v[7]:.3f} (expect ~+5)")
    print(f"direction[23] = {v[23]:.3f} (expect ~-5)")
    print("DIM selector self-test OK")