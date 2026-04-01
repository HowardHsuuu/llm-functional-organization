#!/usr/bin/env python3
"""
Causal Relevance Validation via Loss-Based Ablation

For each domain, test whether localized units are causally relevant:
  ablate domain-selective units → localizer target loss increases → vs random.

Tests all 4 components × 3 k values = 12 combinations per domain.
Reports best combination per domain.

Reuses localization results from causal_v4 (localization.json + control_means.json).
Reuses ComponentAblationHook from mlp_causal_v3.py.

Usage:
    PYTHONPATH=/root/brain-like-eval \
    python scripts/causal_relevance.py \
        --model-name "meta-llama/Llama-3.1-8B" \
        --results-dir "outputs/results/Llama-3.1-8B_n500" \
        --config configs/models/llama31_8b.yaml \
        --n-random 10
"""

import os, gc, json, argparse, time
import numpy as np
from typing import Dict, List
import torch

DOMAINS = ["language", "reasoning", "emotion", "tom"]
COMPONENTS = ["hidden_state", "attn_head", "gate", "mlp_intermediate"]
K_PERCENTS = [1.0, 5.0, 10.0]


# =====================================================================
# 1. Loss computation
# =====================================================================

def compute_losses(model, tokenizer, texts, max_length=512):
    """Per-sample mean CE loss."""
    losses = []
    for text in texts:
        inputs = tokenizer(text, return_tensors="pt", truncation=True,
                          max_length=max_length).to(next(model.parameters()).device)
        with torch.no_grad():
            out = model(**inputs, labels=inputs["input_ids"])
            losses.append(out.loss.item())
    return losses


def mean_loss(model, tokenizer, texts, max_length=512):
    """Mean loss across all samples."""
    losses = compute_losses(model, tokenizer, texts, max_length)
    return float(np.mean(losses)) if losses else 0.0


# =====================================================================
# 2. Ablation hook (reuse from mlp_causal_v3)
# =====================================================================

class ComponentAblationHook:
    """Unified ablation hook for any component. Zero ablation (clamp to 0)."""

    def __init__(self, model):
        self.model = model
        self.handles = []

    def attach(self, component, ablation_map):
        """
        component: one of COMPONENTS
        ablation_map: {layer_idx (int): [unit_indices]}
        """
        self.detach()
        for layer_idx, units in ablation_map.items():
            if not units:
                continue
            layer_module = self.model.model.layers[layer_idx]
            unit_indices = torch.tensor(units, dtype=torch.long)

            if component == "hidden_state":
                def make_hook(idx):
                    def hook_fn(module, inp, output):
                        hs = output[0] if isinstance(output, tuple) else output
                        device = hs.device
                        hs = hs.clone()
                        hs[:, :, idx.to(device)] = 0.0
                        if isinstance(output, tuple):
                            return (hs,) + output[1:]
                        return hs
                    return hook_fn
                h = layer_module.register_forward_hook(
                    make_hook(unit_indices))

            elif component == "attn_head":
                num_heads = self.model.config.num_attention_heads
                head_dim = self.model.config.hidden_size // num_heads
                def make_hook(head_idx, nh, hd):
                    def hook_fn(module, inp):
                        x = inp[0]
                        device = x.device
                        B, S, _ = x.shape
                        x = x.clone().view(B, S, nh, hd)
                        for hi in head_idx:
                            hi = int(hi)
                            x[:, :, hi, :] = 0.0
                        x = x.view(B, S, nh * hd)
                        return (x,) + inp[1:]
                    return hook_fn
                h = layer_module.self_attn.o_proj.register_forward_pre_hook(
                    make_hook(unit_indices, num_heads, head_dim))

            elif component == "gate":
                def make_hook(idx):
                    def hook_fn(module, inp, output):
                        output = output.clone()
                        output[:, :, idx.to(output.device)] = 0.0
                        return output
                    return hook_fn
                h = layer_module.mlp.gate_proj.register_forward_hook(
                    make_hook(unit_indices))

            elif component == "mlp_intermediate":
                def make_hook(idx):
                    def hook_fn(module, inp):
                        x = inp[0]
                        x = x.clone()
                        x[:, :, idx.to(x.device)] = 0.0
                        return (x,) + inp[1:]
                    return hook_fn
                h = layer_module.mlp.down_proj.register_forward_pre_hook(
                    make_hook(unit_indices))
            else:
                raise ValueError(f"Unknown component: {component}")
            self.handles.append(h)

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []


# =====================================================================
# 3. Random ablation map generation
# =====================================================================

def make_random_ablation_map(component, n_units, model_config, rng):
    """Generate a random ablation map with the same number of units."""
    n_layers = model_config.num_hidden_layers

    if component == "attn_head":
        n_heads = model_config.num_attention_heads
        all_possible = [(l, h) for l in range(n_layers) for h in range(n_heads)]
    elif component == "hidden_state":
        D = model_config.hidden_size
        all_possible = [(l, d) for l in range(n_layers) for d in range(D)]
    elif component in ("gate", "mlp_intermediate"):
        D = model_config.intermediate_size
        all_possible = [(l, d) for l in range(n_layers) for d in range(D)]
    else:
        raise ValueError(f"Unknown component: {component}")

    indices = rng.choice(len(all_possible), min(n_units, len(all_possible)),
                         replace=False)
    selected = [all_possible[i] for i in indices]
    rand_map = {}
    for l, u in selected:
        rand_map.setdefault(l, []).append(u)
    return rand_map


# =====================================================================
# 4. Main experiment
# =====================================================================

def run_causal_relevance(
    model, tokenizer,
    localizer_texts,   # {domain: {"target": [texts], "control": [texts]}}
    localization,       # {domain: {component: {ablation_maps, control_means, ...}}}
    n_random=10,
    seed=42,
):
    rng = np.random.RandomState(seed)
    hook = ComponentAblationHook(model)

    print("\n" + "=" * 70)
    print("CAUSAL RELEVANCE VALIDATION")
    print(f"  Components: {COMPONENTS}")
    print(f"  k values: {K_PERCENTS}")
    print(f"  Random runs: {n_random}")
    print("=" * 70)

    # --- Baseline losses (no ablation) ---
    print("\n  Computing baselines...")
    baselines = {}
    for domain in DOMAINS:
        if domain not in localizer_texts:
            print(f"    [SKIP] {domain}: no localizer texts")
            continue
        texts = localizer_texts[domain]["target"]
        t0 = time.time()
        bl = mean_loss(model, tokenizer, texts)
        dt = time.time() - t0
        baselines[domain] = bl
        print(f"    {domain}: baseline_loss={bl:.4f} "
              f"({len(texts)} samples, {dt:.0f}s)")

    # --- Main sweep ---
    all_results = {"baselines": baselines, "experiments": {}}

    for domain in DOMAINS:
        if domain not in baselines:
            continue
        if domain not in localization:
            print(f"\n  [SKIP] {domain}: no localization data")
            continue

        bl = baselines[domain]
        texts = localizer_texts[domain]["target"]
        domain_results = {}

        print(f"\n{'='*70}")
        print(f"  DOMAIN: {domain.upper()} (baseline_loss={bl:.4f})")
        print(f"{'='*70}")

        for component in COMPONENTS:
            if component not in localization[domain]:
                print(f"\n    [SKIP] {component}: not in localization")
                continue

            comp_loc = localization[domain][component]
            abl_maps_all = comp_loc.get("ablation_maps", {})

            for k_pct in K_PERCENTS:
                k_key = str(k_pct)
                if k_key not in abl_maps_all:
                    continue

                abl_map = {int(l): [int(u) for u in us]
                           for l, us in abl_maps_all[k_key].items()}
                n_units = sum(len(v) for v in abl_map.values())
                n_layers = len(abl_map)

                # --- Specific ablation (zero ablation) ---
                hook.attach(component, abl_map)
                spec_loss = mean_loss(model, tokenizer, texts)
                hook.detach()
                delta_spec = spec_loss - bl

                # --- Random ablation (zero ablation) ---
                delta_rands = []
                for r in range(n_random):
                    rand_map = make_random_ablation_map(
                        component, n_units, model.config, rng)
                    hook.attach(component, rand_map)
                    rand_loss = mean_loss(model, tokenizer, texts)
                    hook.detach()
                    delta_rands.append(rand_loss - bl)

                rand_mean = np.mean(delta_rands)
                rand_std = np.std(delta_rands)

                # p-value: proportion of random runs with delta >= specific
                n_exceed = sum(1 for d in delta_rands if d >= delta_spec)
                p_value = (n_exceed + 1) / (n_random + 1)

                # Selectivity ratio
                if rand_mean > 0:
                    sel_ratio = delta_spec / rand_mean
                elif rand_mean == 0:
                    sel_ratio = float('inf') if delta_spec > 0 else 0.0
                else:
                    sel_ratio = delta_spec / rand_mean  # both could be negative

                sig = "***" if p_value < 0.001 else ("**" if p_value < 0.01
                       else ("*" if p_value < 0.05 else ""))

                print(f"    {component:>18s} k={k_pct:4.1f}% "
                      f"({n_units:>5d} units, {n_layers:>2d} layers): "
                      f"Δspec={delta_spec:+.4f}, "
                      f"Δrand={rand_mean:+.4f}±{rand_std:.4f}, "
                      f"ratio={sel_ratio:.2f}x, "
                      f"p={p_value:.3f} {sig}")

                result_key = f"{component}_k{k_pct}"
                domain_results[result_key] = {
                    "component": component,
                    "k_percent": k_pct,
                    "n_units": n_units,
                    "n_layers": n_layers,
                    "baseline_loss": float(bl),
                    "specific_loss": float(spec_loss),
                    "delta_specific": float(delta_spec),
                    "random_deltas": [float(d) for d in delta_rands],
                    "random_mean": float(rand_mean),
                    "random_std": float(rand_std),
                    "selectivity_ratio": float(sel_ratio),
                    "p_value": float(p_value),
                }

        all_results["experiments"][domain] = domain_results

    # --- Summary: best per domain ---
    print("\n" + "=" * 70)
    print("SUMMARY: Best causal evidence per domain")
    print("=" * 70)

    for domain in DOMAINS:
        if domain not in all_results["experiments"]:
            continue
        exps = all_results["experiments"][domain]
        if not exps:
            print(f"  {domain}: no experiments")
            continue

        # Find best by selectivity ratio (only where delta_spec > 0)
        best_key = None
        best_ratio = 0
        for key, res in exps.items():
            if res["delta_specific"] > 0 and res["selectivity_ratio"] > best_ratio:
                best_ratio = res["selectivity_ratio"]
                best_key = key

        if best_key:
            res = exps[best_key]
            sig = "***" if res["p_value"] < 0.001 else (
                  "**" if res["p_value"] < 0.01 else (
                  "*" if res["p_value"] < 0.05 else " (n.s.)"))
            print(f"  {domain:>12s}: {res['component']:>18s} k={res['k_percent']:.1f}% "
                  f"| Δspec={res['delta_specific']:+.4f} "
                  f"Δrand={res['random_mean']:+.4f} "
                  f"ratio={res['selectivity_ratio']:.2f}x "
                  f"p={res['p_value']:.3f}{sig}")
        else:
            # All delta_spec <= 0, find least negative
            best_key = min(exps.keys(), key=lambda k: abs(exps[k]["delta_specific"]))
            res = exps[best_key]
            print(f"  {domain:>12s}: NO POSITIVE EFFECT "
                  f"(best: {res['component']} k={res['k_percent']:.1f}%, "
                  f"Δspec={res['delta_specific']:+.4f})")

    return all_results


# =====================================================================
# 5. Main
# =====================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Causal Relevance Validation — Loss-based, all components")
    parser.add_argument("--model-name", type=str,
                        default="meta-llama/Llama-3.1-8B")
    parser.add_argument("--results-dir", type=str, required=True)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--n-random", type=int, default=10)
    parser.add_argument("--random-init", action="store_true")
    parser.add_argument("--dtype", type=str, default="float16")
    args = parser.parse_args()

    import yaml
    if args.config:
        with open(args.config) as f:
            config = yaml.safe_load(f)
    else:
        config = {
            "data": {"language": {"alkhamissi_stimuli_path": "data/stimuli/language/"}},
            "prompts": {
                "language": 'Read the following sentence: "{text}"',
                "emotion": 'Read the following text: "{text}"',
            },
        }

    out_dir = os.path.join(args.results_dir, "causal_relevance")
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 70)
    print("CAUSAL RELEVANCE VALIDATION")
    print("=" * 70)
    print(f"  Model: {args.model_name}")
    print(f"  Random runs: {args.n_random}")

    # --- Load model ---
    print("\n  Loading model...")
    from extraction.hidden_states import load_model_and_tokenizer
    model, tokenizer = load_model_and_tokenizer(
        args.model_name, dtype=args.dtype, random_init=args.random_init)

    # --- Load localizer texts ---
    print("\n  Loading localizer stimuli...")
    from data.loaders import (
        load_language_localizer, load_reasoning_localizer,
        load_emotion_localizer, load_tom_localizer,
    )

    localizer_texts = {}
    prompt_lang = config.get("prompts", {}).get(
        "language", 'Read the following sentence: "{text}"')
    stimuli_dir = config.get("data", {}).get("language", {}).get(
        "alkhamissi_stimuli_path", "data/stimuli/language/")

    loaders = [
        ("language", lambda: load_language_localizer(stimuli_dir, prompt_lang)),
        ("reasoning", lambda: load_reasoning_localizer()),
        ("emotion", lambda: load_emotion_localizer(
            config.get("prompts", {}).get("emotion",
                'Read the following text: "{text}"'))),
        ("tom", lambda: load_tom_localizer()),
    ]

    for name, loader_fn in loaders:
        try:
            t, c = loader_fn()
            localizer_texts[name] = {
                "target": [s["text"] for s in t],
                "control": [s["text"] for s in c],
            }
            print(f"    {name}: {len(t)} target, {len(c)} control")
        except Exception as e:
            print(f"    [SKIP] {name}: {e}")

    # --- Load localization results ---
    print("\n  Loading localization results...")
    loc_path = os.path.join(args.results_dir, "causal_v4", "localization.json")

    if not os.path.exists(loc_path):
        print(f"  [ERROR] Not found: {loc_path}")
        return

    with open(loc_path) as f:
        localization = json.load(f)

    # --- Run ---
    results = run_causal_relevance(
        model, tokenizer,
        localizer_texts=localizer_texts,
        localization=localization,
        n_random=args.n_random,
        seed=42,
    )

    # --- Save ---
    out_path = os.path.join(out_dir, "causal_relevance.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved: {out_path}")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()