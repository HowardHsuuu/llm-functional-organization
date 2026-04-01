#!/usr/bin/env python3
"""
Quick test: re-localize language with np.abs() (AlKhamissi's method)
and run zero ablation to check if it reproduces drastic deficits.

Uses cached hidden states from outputs/hidden_states/.
"""

import os, json, argparse, time
import numpy as np
import torch
from scipy.stats import ttest_ind

DOMAINS = ["language", "reasoning", "emotion", "tom"]


def extract_hidden_states(model, tokenizer, texts, max_length=512):
    """Extract last-token hidden states at every layer."""
    all_hs = []
    for text in texts:
        inputs = tokenizer(text, return_tensors="pt", truncation=True,
                          max_length=max_length).to(next(model.parameters()).device)
        with torch.no_grad():
            out = model(**inputs, output_hidden_states=True)
        # out.hidden_states: tuple of (n_layers+1, B, S, D)
        # Take last token from each layer (skip embedding layer [0])
        hs = torch.stack([h[0, -1, :] for h in out.hidden_states[1:]]).cpu().numpy()
        all_hs.append(hs)  # (n_layers, D)
    return np.stack(all_hs)  # (N, n_layers, D)


def relocalize_with_abs(model, tokenizer, target_texts, control_texts, k_percent=1.0):
    """
    Re-do localization using |activation| before t-test,
    matching AlKhamissi et al.'s methodology.
    """
    print("    Extracting target hidden states...")
    T = extract_hidden_states(model, tokenizer, target_texts)
    print("    Extracting control hidden states...")
    C = extract_hidden_states(model, tokenizer, control_texts)
    n_layers = T.shape[1]
    D = T.shape[2]

    print(f"  target={T.shape}, control={C.shape}")

    # Global t-test with abs (AlKhamissi's method)
    all_t_tuples = []  # (layer, dim, t_value)
    for layer in range(n_layers):
        T_abs = np.abs(T[:, layer, :])  # KEY DIFFERENCE: np.abs()
        C_abs = np.abs(C[:, layer, :])
        t_vals, _ = ttest_ind(T_abs, C_abs, axis=0, equal_var=False)
        t_vals = np.nan_to_num(t_vals, nan=0.0, posinf=0.0, neginf=0.0)
        for d in range(D):
            all_t_tuples.append((layer, d, float(t_vals[d])))

    # Also do WITHOUT abs for comparison
    all_t_tuples_noabs = []
    for layer in range(n_layers):
        t_vals, _ = ttest_ind(T[:, layer, :], C[:, layer, :], axis=0, equal_var=False)
        t_vals = np.nan_to_num(t_vals, nan=0.0, posinf=0.0, neginf=0.0)
        for d in range(D):
            all_t_tuples_noabs.append((layer, d, float(t_vals[d])))

    total_units = n_layers * D

    # Sort and select top-k%
    all_t_tuples.sort(key=lambda x: x[2], reverse=True)
    all_t_tuples_noabs.sort(key=lambda x: x[2], reverse=True)

    n_select = max(1, int(total_units * k_percent / 100))

    abs_selected = set((l, d) for l, d, _ in all_t_tuples[:n_select])
    noabs_selected = set((l, d) for l, d, _ in all_t_tuples_noabs[:n_select])

    overlap = len(abs_selected & noabs_selected)
    print(f"  k={k_percent}%: {n_select} units")
    print(f"  Overlap between abs and no-abs: {overlap}/{n_select} "
          f"({100*overlap/n_select:.1f}%)")

    # Build ablation map for abs version
    abl_map = {}
    for l, d, _ in all_t_tuples[:n_select]:
        abl_map.setdefault(l, []).append(d)

    print(f"  Abs localization: {n_select} units across {len(abl_map)} layers")
    print(f"  Top t-values (abs): {all_t_tuples[0][2]:.2f}, "
          f"{all_t_tuples[n_select-1][2]:.2f}")
    print(f"  Top t-values (no-abs): {all_t_tuples_noabs[0][2]:.2f}, "
          f"{all_t_tuples_noabs[n_select-1][2]:.2f}")

    return abl_map, n_select


def compute_losses(model, tokenizer, texts, max_length=512):
    losses = []
    for text in texts:
        inputs = tokenizer(text, return_tensors="pt", truncation=True,
                          max_length=max_length).to(next(model.parameters()).device)
        with torch.no_grad():
            out = model(**inputs, labels=inputs["input_ids"])
            losses.append(out.loss.item())
    return losses


class ZeroAblationHook:
    """Zero-ablate specific dims in the residual stream."""
    def __init__(self, model):
        self.model = model
        self.handles = []

    def attach(self, ablation_map):
        self.detach()
        for layer_idx, dims in ablation_map.items():
            layer_module = self.model.model.layers[layer_idx]
            dim_indices = torch.tensor(dims, dtype=torch.long)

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
            h = layer_module.register_forward_hook(make_hook(dim_indices))
            self.handles.append(h)

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", type=str,
                        default="meta-llama/Llama-3.1-8B")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--k-percent", type=float, default=1.0)
    parser.add_argument("--n-random", type=int, default=5)
    parser.add_argument("--dtype", type=str, default="float16")
    args = parser.parse_args()

    import yaml
    if args.config:
        with open(args.config) as f:
            config = yaml.safe_load(f)
    else:
        config = {
            "data": {"language": {"alkhamissi_stimuli_path": "data/stimuli/language/"}},
            "prompts": {"language": 'Read the following sentence: "{text}"'},
        }

    print("=" * 70)
    print("ABS vs NO-ABS LOCALIZATION TEST")
    print("=" * 70)

    # --- Load model ---
    print("\n  Loading model...")
    from extraction.hidden_states import load_model_and_tokenizer
    model, tokenizer = load_model_and_tokenizer(
        args.model_name, dtype=args.dtype)

    # --- Load localizer texts ---
    print("\n  Loading localizer texts...")
    from data.loaders import load_language_localizer
    prompt = config.get("prompts", {}).get("language",
        'Read the following sentence: "{text}"')
    stimuli_dir = config.get("data", {}).get("language", {}).get(
        "alkhamissi_stimuli_path", "data/stimuli/language/")
    t, c = load_language_localizer(stimuli_dir, prompt)
    target_texts = [s["text"] for s in t]
    control_texts = [s["text"] for s in c]
    print(f"    {len(target_texts)} target, {len(control_texts)} control")

    # --- Re-localize with abs ---
    print("\n  Re-localizing with abs...")
    abs_abl_map, n_select = relocalize_with_abs(
        model, tokenizer, target_texts, control_texts,
        k_percent=args.k_percent)

    # --- Baseline ---
    print("\n  Computing baseline...")
    baseline_losses = compute_losses(model, tokenizer, target_texts)
    bl_mean = np.mean(baseline_losses)
    print(f"    Baseline loss: {bl_mean:.4f}")

    # --- Abs localization ablation ---
    print("\n  Ablating abs-localized units...")
    hook = ZeroAblationHook(model)
    hook.attach(abs_abl_map)
    abs_losses = compute_losses(model, tokenizer, target_texts)
    abs_mean = np.mean(abs_losses)
    hook.detach()
    print(f"    Abs-ablated loss: {abs_mean:.4f} (Δ={abs_mean - bl_mean:+.4f})")

    # --- Random ablation ---
    print(f"\n  Random ablation ({args.n_random} runs)...")
    rng = np.random.RandomState(42)
    n_layers = model.config.num_hidden_layers
    D = model.config.hidden_size
    rand_deltas = []
    for r in range(args.n_random):
        all_possible = [(l, d) for l in range(n_layers) for d in range(D)]
        indices = rng.choice(len(all_possible), n_select, replace=False)
        rand_map = {}
        for i in indices:
            l, d = all_possible[i]
            rand_map.setdefault(l, []).append(d)
        hook.attach(rand_map)
        rand_losses = compute_losses(model, tokenizer, target_texts)
        rand_mean = np.mean(rand_losses)
        hook.detach()
        rand_deltas.append(rand_mean - bl_mean)

    rand_delta_mean = np.mean(rand_deltas)
    rand_delta_std = np.std(rand_deltas)
    abs_delta = abs_mean - bl_mean

    print(f"\n  RESULTS:")
    print(f"    Baseline:    {bl_mean:.4f}")
    print(f"    Abs-ablated: {abs_mean:.4f} (Δ={abs_delta:+.4f})")
    print(f"    Random mean: {bl_mean + rand_delta_mean:.4f} "
          f"(Δ={rand_delta_mean:+.4f} ± {rand_delta_std:.4f})")
    if rand_delta_mean > 0:
        print(f"    Ratio: {abs_delta/rand_delta_mean:.2f}x")
    n_exceed = sum(1 for d in rand_deltas if d >= abs_delta)
    p = (n_exceed + 1) / (args.n_random + 1)
    print(f"    p-value: {p:.4f}")


if __name__ == "__main__":
    main()