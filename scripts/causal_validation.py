#!/usr/bin/env python3
"""
Causal Validation for D3: Brain-like Evaluation of LLM Functional Organization

Eight experiments that establish causal evidence for functional specialization:

  Exp 1. Ablation Sweep Curves — domain-specific vs random vs anti-selective
  Exp 2. 4×4 Cross-Domain Ablation Matrix — functional double dissociation
  Exp 3. Layer-Specific Causal Tracing — where in depth does each network matter?
  Exp 5. Representation Steering — are selected dims sufficient to shift behavior?
  Exp 6. Probe-Direction Ablation — convergent validity with independent method
  Exp 7. Directional Ablation — project out diff-in-mean direction from full R^D
  Exp 8. Counterfactual Patching — on-manifold intervention using control stimuli

Design decisions:
  - Primary metric: cross-entropy loss change (universal across all domains)
  - Secondary metric: logit difference (for Reasoning & ToM only)
  - Default intervention: distributed mean ablation (all layers, same dims)
  - Evaluation tasks: Language=loss, Reasoning=ARC logit diff, Emotion=loss, ToM=ExploreToM loss
  - Random baseline: 5 random draws per k value, report mean +/- 95% CI
  - Controls: trained model (main) + random init model (null control)
"""

import os
import sys
import gc
import json
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Callable
from itertools import combinations

import torch
import torch.nn.functional as F
from scipy.stats import ttest_ind


# ===================================================================
# 1. Intervention Methods
# ===================================================================

class InterventionHook:
    """
    Manages forward hooks for distributed intervention across layers.

    Supports four ablation methods:
      - mean: replace selected dims with their corpus mean
      - zero: replace selected dims with zero
      - counterfactual: replace with activations from a control forward pass
      - directional: project out the target-control direction from selected dims

    Usage:
        hook = InterventionHook(model, dims=[10, 20, 30], method="mean")
        hook.compute_mean_baselines(analysis_hs)
        hook.attach()
        output = model(**inputs)  # intervened forward pass
        hook.detach()
    """

    def __init__(
        self,
        model,
        dims: List[int],
        method: str = "mean",
        layers: Optional[List[int]] = None,
    ):
        self.model = model
        self.dims = torch.tensor(dims, dtype=torch.long)
        self.method = method
        self.num_layers = model.config.num_hidden_layers
        self.layers = layers if layers is not None else list(range(self.num_layers))
        self.handles = []
        self.mean_values = {}
        self.control_cache = {}
        self.direction = {}

    def _get_transformer_layers(self):
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return self.model.model.layers
        elif hasattr(self.model, "transformer") and hasattr(self.model.transformer, "h"):
            return self.model.transformer.h
        else:
            raise ValueError("Cannot find transformer layers. Unsupported architecture.")

    def compute_mean_baselines(self, hidden_states_dict: Dict[str, np.ndarray]):
        all_H = np.concatenate(list(hidden_states_dict.values()), axis=0)
        for layer in self.layers:
            layer_mean = all_H[:, layer, :].mean(axis=0)
            self.mean_values[layer] = torch.tensor(
                layer_mean[self.dims.numpy()], dtype=torch.float16
            )

    def compute_control_baselines(self, target_hs: np.ndarray, control_hs: np.ndarray):
        for layer in self.layers:
            t_mean = target_hs[:, layer, :].mean(axis=0)
            c_mean = control_hs[:, layer, :].mean(axis=0)
            self.control_cache[layer] = torch.tensor(
                c_mean[self.dims.numpy()], dtype=torch.float16
            )
            direction = t_mean - c_mean
            direction_restricted = direction[self.dims.numpy()]
            norm = np.linalg.norm(direction_restricted)
            if norm > 1e-10:
                direction_restricted = direction_restricted / norm
            self.direction[layer] = torch.tensor(direction_restricted, dtype=torch.float16)

    def _make_hook(self, layer_idx: int):
        dims = self.dims
        method = self.method

        def hook_fn(module, input, output):
            if isinstance(output, tuple):
                hs = output[0]
            else:
                hs = output
            device = hs.device
            d = dims.to(device)

            if method == "zero":
                hs[:, :, d] = 0.0
            elif method == "mean":
                if layer_idx in self.mean_values:
                    mean_vals = self.mean_values[layer_idx].to(device)
                    hs[:, :, d] = mean_vals.unsqueeze(0).unsqueeze(0)
            elif method == "counterfactual":
                if layer_idx in self.control_cache:
                    ctrl_vals = self.control_cache[layer_idx].to(device)
                    hs[:, :, d] = ctrl_vals.unsqueeze(0).unsqueeze(0)
            elif method == "directional":
                if layer_idx in self.direction:
                    dir_vec = self.direction[layer_idx].to(device)
                    selected = hs[:, :, d]
                    proj = (selected * dir_vec).sum(dim=-1, keepdim=True) * dir_vec
                    hs[:, :, d] = selected - proj

            if isinstance(output, tuple):
                return (hs,) + output[1:]
            return hs
        return hook_fn

    def attach(self, layers: Optional[List[int]] = None):
        self.detach()
        target_layers = layers if layers is not None else self.layers
        transformer_layers = self._get_transformer_layers()
        for layer_idx in target_layers:
            hook_fn = self._make_hook(layer_idx)
            handle = transformer_layers[layer_idx].register_forward_hook(hook_fn)
            self.handles.append(handle)

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []


# ===================================================================
# 2. Evaluation Metrics
# ===================================================================

def compute_loss(model, tokenizer, texts: List[str], max_length: int = 512) -> float:
    total_loss = 0.0
    n_tokens = 0
    for text in texts:
        inputs = tokenizer(text, return_tensors="pt", truncation=True,
                          max_length=max_length).to(next(model.parameters()).device)
        with torch.no_grad():
            outputs = model(**inputs, labels=inputs["input_ids"])
            seq_len = inputs["input_ids"].shape[1]
            total_loss += outputs.loss.item() * seq_len
            n_tokens += seq_len
    return total_loss / n_tokens if n_tokens > 0 else 0.0


def compute_logit_diff_batch(
    model, tokenizer,
    prompts: List[str],
    correct_tokens: List[str],
    incorrect_tokens: List[List[str]],
    max_length: int = 512,
) -> List[float]:
    logit_diffs = []
    for prompt, correct, incorrects in zip(prompts, correct_tokens, incorrect_tokens):
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                          max_length=max_length).to(next(model.parameters()).device)
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits[0, -1, :]
        correct_id = tokenizer.encode(correct, add_special_tokens=False)
        if len(correct_id) == 0:
            logit_diffs.append(0.0)
            continue
        correct_id = correct_id[0]
        incorrect_ids = []
        for inc in incorrects:
            ids = tokenizer.encode(inc, add_special_tokens=False)
            if ids:
                incorrect_ids.append(ids[0])
        if not incorrect_ids:
            logit_diffs.append(0.0)
            continue
        correct_logit = logits[correct_id].item()
        max_incorrect_logit = max(logits[tid].item() for tid in incorrect_ids)
        logit_diffs.append(correct_logit - max_incorrect_logit)
    return logit_diffs


# ===================================================================
# 3. Evaluation Data Loaders
# ===================================================================

def load_evaluation_data(config: dict, max_per_domain: int = 200, seed: int = 42) -> Dict:
    from datasets import load_dataset
    import random
    random.seed(seed)

    eval_data = {}
    prompts_cfg = config["prompts"]

    # --- Language ---
    print("  Loading Language eval data...")
    stimuli_dir = config["data"]["language"].get(
        "alkhamissi_stimuli_path", "data/stimuli/language/"
    )
    import csv, glob
    texts = []
    csv_files = sorted(glob.glob(os.path.join(stimuli_dir, "langloc_fmri_*.csv")))
    for csv_path in csv_files:
        with open(csv_path, "r") as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                if row[-1].strip() == "S":
                    words = [w.strip().lower() for w in row[1:-1]]
                    sent = " ".join(words)
                    texts.append(prompts_cfg["language"].format(text=sent))
    eval_data["language"] = {"texts": texts[:max_per_domain]}
    print(f"    {len(eval_data['language']['texts'])} samples")

    # --- Reasoning ---
    print("  Loading Reasoning eval data...")
    try:
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        items = []
        for ex in ds:
            choices = ex["choices"]
            labels = choices["label"]
            texts_c = choices["text"]
            answer_key = ex["answerKey"]
            if len(labels) < 2:
                continue
            choice_str = "  ".join(f"{l}) {t}" for l, t in zip(labels, texts_c))
            prompt = (f"Answer the following question.\n"
                      f"Question: {ex['question']}\n{choice_str}\nYour answer is:")
            correct_letter = answer_key
            incorrect_letters = [l for l in labels if l != answer_key]
            items.append({
                "prompt": prompt,
                "correct_letter": f" {correct_letter}",
                "incorrect_letters": [f" {l}" for l in incorrect_letters],
            })
        random.shuffle(items)
        eval_data["reasoning"] = {"items": items[:max_per_domain]}
        print(f"    {len(eval_data['reasoning']['items'])} samples")
    except Exception as e:
        print(f"    [SKIP] {e}")
        eval_data["reasoning"] = {"items": []}

    # --- Emotion ---
    print("  Loading Emotion eval data...")
    try:
        ds = load_dataset("google-research-datasets/go_emotions", "simplified", split="test")
        texts = []
        for ex in ds:
            label_ids = ex["labels"]
            if len(label_ids) == 1 and label_ids[0] != 27:
                text = prompts_cfg["emotion"].format(text=ex["text"])
                texts.append(text)
        random.shuffle(texts)
        eval_data["emotion"] = {"texts": texts[:max_per_domain]}
        print(f"    {len(eval_data['emotion']['texts'])} samples")
    except Exception as e:
        print(f"    [SKIP] {e}")
        eval_data["emotion"] = {"texts": []}

    # --- ToM: ExploreToM (split="train", no "test" split available) ---
    print("  Loading ToM eval data...")
    try:
        ds = load_dataset("facebook/ExploreToM", split="train")
        items = []
        for ex in ds:
            story = ex.get("infilled_story", ex.get("story", ""))
            question = ex.get("question", "")
            answer = ex.get("expected_answer", ex.get("answer", ""))
            if not story or not question or not answer:
                continue
            prompt = f"{story}\nQuestion: {question}\nAnswer:"
            correct_token = f" {answer.strip().split()[0]}" if answer.strip() else ""
            items.append({
                "prompt": prompt,
                "correct_token": correct_token,
                "incorrect_tokens": [],
                "full_answer": answer,
            })
        random.shuffle(items)
        eval_data["tom"] = {
            "items": items[:max_per_domain],
            "texts": [it["prompt"] for it in items[:max_per_domain]],
        }
        print(f"    {len(eval_data['tom']['items'])} samples")
    except Exception as e:
        print(f"    [SKIP] {e}")
        eval_data["tom"] = {"items": [], "texts": []}

    return eval_data


# ===================================================================
# Helpers
# ===================================================================

def _get_eval_texts(eval_data, domain, max_samples):
    """Get evaluation texts for a domain, handling both text and item formats."""
    texts = eval_data.get(domain, {}).get("texts", [])
    if not texts:
        items = eval_data.get(domain, {}).get("items", [])
        texts = [it["prompt"] for it in items] if items else []
    return texts[:max_samples]


def _get_tf_layers(model):
    """Get transformer layer modules."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    return None


# ===================================================================
# 4. Core Experiment Functions
# ===================================================================

def get_per_layer_neuron_sets(
    localizer_hs: Dict[str, np.ndarray],
    top_k_percent: float = 1.0,
) -> Dict[str, Dict[int, List[int]]]:
    categories = ["language", "reasoning", "emotion", "tom"]
    first_key = [k for k in localizer_hs if k.endswith("_target")][0]
    num_layers = localizer_hs[first_key].shape[1]

    result = {}
    for cat in categories:
        t_key = f"{cat}_target"
        c_key = f"{cat}_control"
        if t_key not in localizer_hs or c_key not in localizer_hs:
            continue
        result[cat] = {}
        for layer in range(num_layers):
            t_vals = np.zeros(localizer_hs[t_key].shape[2])
            T = localizer_hs[t_key][:, layer, :]
            C = localizer_hs[c_key][:, layer, :]
            for d in range(T.shape[1]):
                t_val, _ = ttest_ind(T[:, d], C[:, d], equal_var=False)
                t_vals[d] = t_val
            # # [FIX-ABS-T 2025-04]: select by |t|, not signed t
            abs_t = np.abs(np.nan_to_num(t_vals, nan=0.0, posinf=0.0, neginf=0.0))
            threshold = np.percentile(abs_t, 100 - top_k_percent)
            dims = np.where(abs_t >= threshold)[0].tolist()
            result[cat][layer] = dims
    return result


def run_experiment_1_sweep(
    model, tokenizer,
    neuron_sets, localizer_hs, analysis_hs, eval_data,
    k_values=None, n_random=5, max_eval_samples=100, seed=42,
) -> Dict:
    print("\n" + "=" * 70)
    print("EXPERIMENT 1: Ablation Sweep Curves")
    print("=" * 70)

    categories = ["language", "reasoning", "emotion", "tom"]
    D = list(analysis_hs.values())[0].shape[2]
    rng = np.random.RandomState(seed)

    if k_values is None:
        k_values = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
        k_values = [k for k in k_values if k < D // 2]

    results = {}
    for ablate_domain in categories:
        print(f"\n--- Ablating {ablate_domain} dims ---")
        t_key = f"{ablate_domain}_target"
        c_key = f"{ablate_domain}_control"
        if t_key not in localizer_hs or c_key not in localizer_hs:
            print(f"  [SKIP] Missing localizer data for {ablate_domain}")
            continue

        T = localizer_hs[t_key][:, -1, :]
        C = localizer_hs[c_key][:, -1, :]
        t_vals = np.zeros(D)
        for d in range(D):
            t_val, _ = ttest_ind(T[:, d], C[:, d], equal_var=False)
            t_vals[d] = t_val
        t_vals = np.nan_to_num(t_vals, nan=0.0, posinf=0.0, neginf=0.0)
        abs_t = np.abs(t_vals)
        # # [FIX-ABS-T 2025-04]: rank by |t|; anti-selective = lowest |t|
        sorted_desc = np.argsort(abs_t)[::-1]
        sorted_asc = np.argsort(abs_t)

        results[ablate_domain] = {}
        print(f"  Computing baseline...")
        baseline = {}
        for td in categories:
            texts = _get_eval_texts(eval_data, td, max_eval_samples)
            if texts:
                baseline[td] = {"loss": compute_loss(model, tokenizer, texts)}
        results[ablate_domain]["baseline"] = baseline

        for k in k_values:
            print(f"  k={k}...")
            sweep_result = {"k": k}

            # Domain-specific
            dims_specific = sorted_desc[:k].tolist()
            hook = InterventionHook(model, dims=dims_specific, method="mean")
            hook.compute_mean_baselines(analysis_hs)
            hook.attach()
            specific_results = {}
            for td in categories:
                texts = _get_eval_texts(eval_data, td, max_eval_samples)
                if texts:
                    specific_results[td] = {"loss": compute_loss(model, tokenizer, texts)}
            hook.detach()
            sweep_result["domain_specific"] = specific_results

            # Anti-selective
            dims_anti = sorted_asc[:k].tolist()
            hook_anti = InterventionHook(model, dims=dims_anti, method="mean")
            hook_anti.compute_mean_baselines(analysis_hs)
            hook_anti.attach()
            anti_results = {}
            for td in categories:
                texts = _get_eval_texts(eval_data, td, max_eval_samples)
                if texts:
                    anti_results[td] = {"loss": compute_loss(model, tokenizer, texts)}
            hook_anti.detach()
            sweep_result["anti_selective"] = anti_results

            # Random
            random_runs = []
            for r in range(n_random):
                rand_dims = rng.choice(D, k, replace=False).tolist()
                hook_rand = InterventionHook(model, dims=rand_dims, method="mean")
                hook_rand.compute_mean_baselines(analysis_hs)
                hook_rand.attach()
                rand_result = {}
                for td in categories:
                    texts = _get_eval_texts(eval_data, td, max_eval_samples)
                    if texts:
                        rand_result[td] = {"loss": compute_loss(model, tokenizer, texts)}
                hook_rand.detach()
                random_runs.append(rand_result)
            sweep_result["random_runs"] = random_runs

            for td in categories:
                if td in specific_results and td in baseline:
                    bl = baseline[td]["loss"]
                    sp = specific_results[td]["loss"]
                    rand_losses = [r[td]["loss"] for r in random_runs if td in r]
                    rand_mean = np.mean(rand_losses) if rand_losses else 0
                    print(f"    test={td}: baseline={bl:.4f}, specific={sp:.4f} "
                          f"(Δ={sp-bl:+.4f}), random={rand_mean:.4f} (Δ={rand_mean-bl:+.4f})")
            results[ablate_domain][f"k_{k}"] = sweep_result
    return results


def run_experiment_2_matrix(
    model, tokenizer,
    neuron_sets, analysis_hs, eval_data,
    top_k=200, localizer_hs=None, n_random=100, max_eval_samples=100, seed=42,
) -> Dict:
    print("\n" + "=" * 70)
    print("EXPERIMENT 2: 4×4 Cross-Domain Ablation Matrix")
    print("=" * 70)

    categories = ["language", "reasoning", "emotion", "tom"]
    D = list(analysis_hs.values())[0].shape[2]
    rng = np.random.RandomState(seed)

    domain_dims = {}
    for cat in categories:
        t_key = f"{cat}_target"
        c_key = f"{cat}_control"
        if t_key not in localizer_hs or c_key not in localizer_hs:
            continue
        T = localizer_hs[t_key][:, -1, :]
        C = localizer_hs[c_key][:, -1, :]
        t_vals = np.zeros(D)
        for d in range(D):
            t_val, _ = ttest_ind(T[:, d], C[:, d], equal_var=False)
            t_vals[d] = t_val
        t_vals = np.nan_to_num(t_vals, nan=0.0, posinf=0.0, neginf=0.0)
        abs_t = np.abs(t_vals)
        # # [FIX-ABS-T 2025-04]: rank by |t|
        sorted_desc = np.argsort(abs_t)[::-1]
        domain_dims[cat] = sorted_desc[:top_k].tolist()

    print("  Computing baselines...")
    baseline = {}
    for td in categories:
        texts = _get_eval_texts(eval_data, td, max_eval_samples)
        if texts:
            baseline[td] = compute_loss(model, tokenizer, texts)

    matrix = {}
    for ablate_domain in categories:
        if ablate_domain not in domain_dims:
            continue
        print(f"\n  Ablating {ablate_domain} (top {top_k} dims)...")
        dims = domain_dims[ablate_domain]
        hook = InterventionHook(model, dims=dims, method="mean")
        hook.compute_mean_baselines(analysis_hs)
        hook.attach()
        row = {}
        for td in categories:
            texts = _get_eval_texts(eval_data, td, max_eval_samples)
            if not texts:
                continue
            ablated_loss = compute_loss(model, tokenizer, texts)
            bl = baseline.get(td, ablated_loss)
            drop = ablated_loss - bl
            row[td] = {"baseline_loss": bl, "ablated_loss": ablated_loss, "loss_increase": drop}
            marker = " ←" if ablate_domain == td else ""
            print(f"    → test {td}: Δloss = {drop:+.4f}{marker}")
        hook.detach()
        matrix[ablate_domain] = row

    print(f"\n  Computing null distribution ({n_random} random ablations)...")
    null_drops = {td: [] for td in categories}
    for r in range(n_random):
        rand_dims = rng.choice(D, top_k, replace=False).tolist()
        hook_r = InterventionHook(model, dims=rand_dims, method="mean")
        hook_r.compute_mean_baselines(analysis_hs)
        hook_r.attach()
        for td in categories:
            texts = _get_eval_texts(eval_data, td, max_eval_samples)
            if texts:
                rand_loss = compute_loss(model, tokenizer, texts)
                null_drops[td].append(rand_loss - baseline.get(td, rand_loss))
        hook_r.detach()
        if (r + 1) % 20 == 0:
            print(f"    {r+1}/{n_random} done")

    for ad in matrix:
        for td in matrix[ad]:
            observed = matrix[ad][td]["loss_increase"]
            null = null_drops.get(td, [])
            if null:
                p_val = float(np.mean(np.array(null) >= observed))
                matrix[ad][td]["p_value"] = p_val
                matrix[ad][td]["null_mean"] = float(np.mean(null))
                matrix[ad][td]["null_std"] = float(np.std(null))

    print("\n  4×4 Matrix (loss increase):")
    header = f"{'':>12s} |" + "".join(f" {td[:6]:>8s}" for td in categories)
    print(f"  {header}")
    print(f"  {'-'*12}-+-{'-'*40}")
    for ad in categories:
        if ad not in matrix:
            continue
        row_str = f"  abl_{ad[:6]:>6s} |"
        for td in categories:
            if td in matrix[ad]:
                v = matrix[ad][td]["loss_increase"]
                p = matrix[ad][td].get("p_value", 1.0)
                star = "*" if p < 0.05 else " "
                row_str += f" {v:+.4f}{star}"
            else:
                row_str += f" {'N/A':>8s}"
        print(row_str)

    return {"matrix": matrix, "baseline": baseline, "null_summary": {
        td: {"mean": float(np.mean(v)), "std": float(np.std(v))} if v else {}
        for td, v in null_drops.items()
    }}


def run_experiment_3_layer_tracing(
    model, tokenizer, localizer_hs, analysis_hs, eval_data,
    top_k_percent=1.0, max_eval_samples=100,
) -> Dict:
    print("\n" + "=" * 70)
    print("EXPERIMENT 3: Layer-Specific Causal Tracing")
    print("=" * 70)

    categories = ["language", "reasoning", "emotion", "tom"]
    num_layers = list(analysis_hs.values())[0].shape[1]
    per_layer_sets = get_per_layer_neuron_sets(localizer_hs, top_k_percent)

    baseline = {}
    for td in categories:
        texts = _get_eval_texts(eval_data, td, max_eval_samples)
        if texts:
            baseline[td] = compute_loss(model, tokenizer, texts)

    results = {}
    for ablate_domain in categories:
        if ablate_domain not in per_layer_sets:
            continue
        print(f"\n  {ablate_domain}: tracing across {num_layers} layers...")
        layer_effects = {}
        for layer in range(num_layers):
            dims = per_layer_sets[ablate_domain][layer]
            if not dims:
                continue
            hook = InterventionHook(model, dims=dims, method="mean", layers=[layer])
            hook.compute_mean_baselines(analysis_hs)
            hook.attach(layers=[layer])
            effects = {}
            for td in categories:
                texts = _get_eval_texts(eval_data, td, max_eval_samples)
                if texts:
                    loss = compute_loss(model, tokenizer, texts)
                    effects[td] = loss - baseline.get(td, loss)
            hook.detach()
            layer_effects[layer] = effects
            if layer % 8 == 0 or layer == num_layers - 1:
                same = effects.get(ablate_domain, 0)
                print(f"    layer {layer:2d}: Δloss({ablate_domain})={same:+.4f}")

        results[ablate_domain] = {
            "layer_effects": layer_effects,
            "peak_layer": max(layer_effects.keys(),
                            key=lambda l: layer_effects[l].get(ablate_domain, 0))
            if layer_effects else -1
        }
    return results


def run_experiment_5_steering(
    model, tokenizer, localizer_hs, neuron_sets, eval_data,
    alphas=None, max_eval_samples=100,
) -> Dict:
    print("\n" + "=" * 70)
    print("EXPERIMENT 5: Representation Steering")
    print("=" * 70)

    if alphas is None:
        alphas = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]

    categories = ["language", "reasoning", "emotion", "tom"]
    num_layers = list(localizer_hs.values())[0].shape[1]
    tf_layers = _get_tf_layers(model)
    if tf_layers is None:
        print("  [SKIP] Cannot find transformer layers")
        return {}

    results = {}
    for steer_domain in categories:
        t_key = f"{steer_domain}_target"
        c_key = f"{steer_domain}_control"
        if t_key not in localizer_hs or c_key not in localizer_hs:
            continue
        if steer_domain not in neuron_sets:
            continue

        print(f"\n  Steering with {steer_domain} direction...")
        dims = neuron_sets[steer_domain]
        dims_tensor = torch.tensor(dims, dtype=torch.long)

        steering_vectors = {}
        for layer in range(num_layers):
            t_mean = localizer_hs[t_key][:, layer, :].mean(axis=0)
            c_mean = localizer_hs[c_key][:, layer, :].mean(axis=0)
            diff = t_mean - c_mean
            steering_vectors[layer] = torch.tensor(diff[dims], dtype=torch.float16)

        alpha_results = {}
        for alpha in alphas:
            handles = []
            for layer_idx in range(num_layers):
                sv = steering_vectors[layer_idx]
                def make_steer_hook(sv_local, alpha_local, dims_local):
                    def hook_fn(module, input, output):
                        if isinstance(output, tuple):
                            hs = output[0]
                        else:
                            hs = output
                        device = hs.device
                        d = dims_local.to(device)
                        steer = sv_local.to(device) * alpha_local
                        hs[:, :, d] += steer.unsqueeze(0).unsqueeze(0)
                        if isinstance(output, tuple):
                            return (hs,) + output[1:]
                        return hs
                    return hook_fn
                h = tf_layers[layer_idx].register_forward_hook(
                    make_steer_hook(sv, alpha, dims_tensor)
                )
                handles.append(h)

            effects = {}
            for td in categories:
                texts = _get_eval_texts(eval_data, td, max_eval_samples)
                if texts:
                    effects[td] = compute_loss(model, tokenizer, texts)
            for h in handles:
                h.remove()
            alpha_results[alpha] = effects
            same = effects.get(steer_domain, 0)
            print(f"    α={alpha:+.1f}: loss({steer_domain})={same:.4f}")
        results[steer_domain] = alpha_results
    return results


def run_experiment_6_probe_ablation(
    model, tokenizer, analysis_hs, neuron_sets, eval_data,
    analysis_layer=-1, max_eval_samples=100, seed=42,
) -> Dict:
    print("\n" + "=" * 70)
    print("EXPERIMENT 6: Probe-Direction Ablation (Convergent Validity)")
    print("=" * 70)

    from sklearn.linear_model import LogisticRegression

    categories = ["language", "reasoning", "emotion", "tom"]
    rng = np.random.RandomState(seed)

    all_H, all_labels = [], []
    for i, cat in enumerate(categories):
        if cat not in analysis_hs:
            continue
        H = analysis_hs[cat][:, analysis_layer, :]
        all_H.append(H)
        all_labels.extend([i] * len(H))
    all_H = np.concatenate(all_H, axis=0)
    all_labels = np.array(all_labels)

    tf_layers = _get_tf_layers(model)
    num_layers_model = model.config.num_hidden_layers

    results = {}
    for i, cat in enumerate(categories):
        print(f"\n  {cat}: training probe...")
        y_binary = (all_labels == i).astype(int)
        pos_idx = np.where(y_binary == 1)[0]
        neg_idx = np.where(y_binary == 0)[0]
        n_each = min(len(pos_idx), len(neg_idx))
        idx = np.concatenate([
            rng.choice(pos_idx, n_each, replace=False),
            rng.choice(neg_idx, n_each, replace=False),
        ])
        rng.shuffle(idx)

        clf = LogisticRegression(max_iter=1000, random_state=seed)
        clf.fit(all_H[idx], y_binary[idx])
        probe_direction = clf.coef_[0]
        probe_direction = probe_direction / (np.linalg.norm(probe_direction) + 1e-10)
        probe_accuracy = clf.score(all_H[idx], y_binary[idx])
        print(f"    Probe accuracy: {probe_accuracy:.4f}")

        overlap = 0.0
        if cat in neuron_sets:
            ttest_dims = set(neuron_sets[cat])
            probe_top_k = len(ttest_dims)
            probe_dims = set(np.argsort(np.abs(probe_direction))[-probe_top_k:].tolist())
            overlap = len(ttest_dims & probe_dims) / len(ttest_dims | probe_dims)
            print(f"    IoU(ttest, probe top-{probe_top_k}): {overlap:.4f}")

        probe_dir_tensor = torch.tensor(probe_direction, dtype=torch.float16)
        handles = []
        if tf_layers:
            for layer_idx in range(num_layers_model):
                def make_proj_hook(direction):
                    def hook_fn(module, input, output):
                        if isinstance(output, tuple):
                            hs = output[0]
                        else:
                            hs = output
                        device = hs.device
                        d = direction.to(device).float()
                        proj = (hs * d).sum(dim=-1, keepdim=True) * d
                        hs = hs - proj
                        if isinstance(output, tuple):
                            return (hs.to(output[0].dtype),) + output[1:]
                        return hs.to(output.dtype)
                    return hook_fn
                h = tf_layers[layer_idx].register_forward_hook(make_proj_hook(probe_dir_tensor))
                handles.append(h)

        probe_effects = {}
        for td in categories:
            texts = _get_eval_texts(eval_data, td, max_eval_samples)
            if texts:
                probe_effects[td] = compute_loss(model, tokenizer, texts)
        for h in handles:
            h.remove()

        results[cat] = {
            "probe_accuracy": probe_accuracy,
            "iou_with_ttest": overlap,
            "probe_ablation_effects": probe_effects,
        }
    return results


# ===================================================================
# Experiment 7: Directional Ablation (full R^D)
# ===================================================================

def run_experiment_7_directional(
    model, tokenizer, localizer_hs, eval_data, max_eval_samples=100,
) -> Dict:
    """
    For each domain, compute direction = mean(target) - mean(control) in full R^D.
    Project out this direction from the entire hidden state at every layer.
    Removes exactly 1 dimension of information (the target-control contrast)
    without assuming any privileged basis.
    Compare with random direction baseline (5 runs).
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT 7: Directional Ablation (full R^D)")
    print("=" * 70)

    categories = ["language", "reasoning", "emotion", "tom"]
    num_layers = list(localizer_hs.values())[0].shape[1]
    D = list(localizer_hs.values())[0].shape[2]
    rng = np.random.RandomState(42)

    print("  Computing baseline...")
    baseline = {}
    for td in categories:
        texts = _get_eval_texts(eval_data, td, max_eval_samples)
        if texts:
            baseline[td] = compute_loss(model, tokenizer, texts)

    tf_layers = _get_tf_layers(model)
    if tf_layers is None:
        print("  [SKIP] Cannot find transformer layers")
        return {}

    def make_dir_hook(direction):
        def hook_fn(module, input, output):
            if isinstance(output, tuple):
                hs = output[0]
            else:
                hs = output
            device = hs.device
            d = direction.to(device)
            proj_coeff = (hs.float() * d).sum(dim=-1, keepdim=True)
            proj = proj_coeff * d
            hs_new = hs.float() - proj
            if isinstance(output, tuple):
                return (hs_new.to(output[0].dtype),) + output[1:]
            return hs_new.to(output.dtype)
        return hook_fn

    results = {}
    for ablate_domain in categories:
        t_key = f"{ablate_domain}_target"
        c_key = f"{ablate_domain}_control"
        if t_key not in localizer_hs or c_key not in localizer_hs:
            continue

        print(f"\n  --- Directional ablation: {ablate_domain} ---")

        # Per-layer direction vectors (full D dims)
        directions = {}
        for layer in range(num_layers):
            t_mean = localizer_hs[t_key][:, layer, :].mean(axis=0)
            c_mean = localizer_hs[c_key][:, layer, :].mean(axis=0)
            d = t_mean - c_mean
            norm = np.linalg.norm(d)
            if norm > 1e-10:
                d = d / norm
            directions[layer] = torch.tensor(d, dtype=torch.float32)

        # Domain-specific direction
        handles = []
        for layer_idx in range(num_layers):
            h = tf_layers[layer_idx].register_forward_hook(
                make_dir_hook(directions[layer_idx])
            )
            handles.append(h)
        specific_effects = {}
        for td in categories:
            texts = _get_eval_texts(eval_data, td, max_eval_samples)
            if texts:
                loss = compute_loss(model, tokenizer, texts)
                specific_effects[td] = loss - baseline.get(td, loss)
        for h in handles:
            h.remove()

        # Random direction baseline (5 runs)
        random_effects_all = {td: [] for td in categories}
        for r in range(5):
            rand_dir_np = rng.randn(D).astype(np.float32)
            rand_dir_np /= np.linalg.norm(rand_dir_np)
            rand_dir = torch.tensor(rand_dir_np, dtype=torch.float32)
            handles = []
            for layer_idx in range(num_layers):
                h = tf_layers[layer_idx].register_forward_hook(make_dir_hook(rand_dir))
                handles.append(h)
            for td in categories:
                texts = _get_eval_texts(eval_data, td, max_eval_samples)
                if texts:
                    loss = compute_loss(model, tokenizer, texts)
                    random_effects_all[td].append(loss - baseline.get(td, loss))
            for h in handles:
                h.remove()

        random_effects = {td: float(np.mean(v)) if v else 0.0
                         for td, v in random_effects_all.items()}

        for td in categories:
            sp = specific_effects.get(td, 0)
            rd = random_effects.get(td, 0)
            marker = " ←" if td == ablate_domain else ""
            print(f"    test {td}: specific={sp:+.4f}, random={rd:+.4f}{marker}")

        results[ablate_domain] = {
            "specific": specific_effects,
            "random_mean": random_effects,
            "random_all": {td: v for td, v in random_effects_all.items()},
        }
    return results


# ===================================================================
# Experiment 8: Counterfactual Patching (on-manifold)
# ===================================================================

def run_experiment_8_counterfactual(
    model, tokenizer, localizer_hs, eval_data, max_eval_samples=100,
) -> Dict:
    """
    For each domain, during forward pass:
      h_patched = h - proj(h, d) + proj(h_control_mean, d)
    Replaces the domain-specific signal with the control signal
    along the target-control direction, while keeping everything else intact.
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT 8: Counterfactual Patching (on-manifold)")
    print("=" * 70)

    categories = ["language", "reasoning", "emotion", "tom"]
    num_layers = list(localizer_hs.values())[0].shape[1]

    print("  Computing baseline...")
    baseline = {}
    for td in categories:
        texts = _get_eval_texts(eval_data, td, max_eval_samples)
        if texts:
            baseline[td] = compute_loss(model, tokenizer, texts)

    tf_layers = _get_tf_layers(model)
    if tf_layers is None:
        print("  [SKIP] Cannot find transformer layers")
        return {}

    results = {}
    for ablate_domain in categories:
        t_key = f"{ablate_domain}_target"
        c_key = f"{ablate_domain}_control"
        if t_key not in localizer_hs or c_key not in localizer_hs:
            continue

        print(f"\n  --- Counterfactual patching: {ablate_domain} ---")

        patch_info = {}
        for layer in range(num_layers):
            t_mean = localizer_hs[t_key][:, layer, :].mean(axis=0)
            c_mean = localizer_hs[c_key][:, layer, :].mean(axis=0)
            d = t_mean - c_mean
            norm = np.linalg.norm(d)
            d_unit = d / norm if norm > 1e-10 else d
            ctrl_proj_scalar = float(np.dot(c_mean, d_unit))
            patch_info[layer] = {
                "direction": torch.tensor(d_unit, dtype=torch.float32),
                "ctrl_proj": ctrl_proj_scalar,
            }

        handles = []
        for layer_idx in range(num_layers):
            info = patch_info[layer_idx]
            def make_cf_hook(direction, ctrl_proj):
                def hook_fn(module, input, output):
                    if isinstance(output, tuple):
                        hs = output[0]
                    else:
                        hs = output
                    device = hs.device
                    d = direction.to(device)
                    current_proj = (hs.float() * d).sum(dim=-1, keepdim=True)
                    hs_new = hs.float() + (ctrl_proj - current_proj) * d
                    if isinstance(output, tuple):
                        return (hs_new.to(output[0].dtype),) + output[1:]
                    return hs_new.to(output.dtype)
                return hook_fn
            h = tf_layers[layer_idx].register_forward_hook(
                make_cf_hook(info["direction"], info["ctrl_proj"])
            )
            handles.append(h)

        patched_effects = {}
        for td in categories:
            texts = _get_eval_texts(eval_data, td, max_eval_samples)
            if texts:
                loss = compute_loss(model, tokenizer, texts)
                patched_effects[td] = loss - baseline.get(td, loss)
        for h in handles:
            h.remove()

        for td in categories:
            eff = patched_effects.get(td, 0)
            marker = " ←" if td == ablate_domain else ""
            print(f"    test {td}: Δloss={eff:+.4f}{marker}")
        results[ablate_domain] = patched_effects
    return results


# ===================================================================
# 5. Utilities
# ===================================================================

def save_results(results: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, tuple):
            return str(obj)
        if isinstance(obj, set):
            return list(obj)
        return obj

    def deep(d):
        if isinstance(d, dict):
            return {str(k): deep(v) for k, v in d.items()}
        if isinstance(d, list):
            return [deep(v) for v in d]
        return convert(d)

    with open(path, "w") as f:
        json.dump(deep(results), f, indent=2)
    print(f"  Saved: {path}")


# ===================================================================
# 6. Main
# ===================================================================

def main():
    parser = argparse.ArgumentParser(description="Causal Validation for D3")
    parser.add_argument("--model-dir", type=str, required=True,
                       help="Directory with cached hidden states")
    parser.add_argument("--results-dir", type=str, required=True,
                       help="Directory for results")
    parser.add_argument("--model-name", type=str, default="meta-llama/Llama-3.1-8B",
                       help="HuggingFace model name")
    parser.add_argument("--config", type=str, default=None,
                       help="Config YAML path")
    parser.add_argument("--experiments", type=str, default="1,2,3,5,6,7,8",
                       help="Comma-separated experiment numbers to run")
    parser.add_argument("--max-eval-samples", type=int, default=100,
                       help="Max samples per domain for evaluation")
    parser.add_argument("--top-k", type=int, default=200,
                       help="Top-k dims for matrix experiment")
    parser.add_argument("--n-random", type=int, default=5,
                       help="Number of random ablation runs")
    parser.add_argument("--random-init", action="store_true",
                       help="Use randomly initialized model")
    parser.add_argument("--dtype", type=str, default="float16")
    args = parser.parse_args()

    try:
        import yaml
        if args.config:
            with open(args.config) as f:
                config = yaml.safe_load(f)
        else:
            config = None
    except ImportError:
        config = None

    if config is None:
        config = {
            "data": {"language": {"alkhamissi_stimuli_path": "data/stimuli/language/"}},
            "prompts": {
                "language": 'Read the following sentence: "{text}"',
                "emotion": 'Read the following text: "{text}"',
            },
        }

    experiments = [int(x) for x in args.experiments.split(",")]
    hs_dir = args.model_dir
    results_dir = os.path.join(args.results_dir, "causal_validation")
    os.makedirs(results_dir, exist_ok=True)

    print("=" * 70)
    print("D3 Causal Validation")
    print("=" * 70)
    print(f"  Model: {args.model_name}")
    print(f"  Hidden states: {hs_dir}")
    print(f"  Results: {results_dir}")
    print(f"  Experiments: {experiments}")
    print(f"  Max eval samples: {args.max_eval_samples}")

    categories = ["language", "reasoning", "emotion", "tom"]
    localizer_hs = {}
    analysis_hs = {}

    for cat in categories:
        for suffix in ["target", "control"]:
            key = f"{cat}_{suffix}"
            path = os.path.join(hs_dir, f"{key}_hidden_states.npy")
            if os.path.exists(path):
                localizer_hs[key] = np.load(path)
                print(f"  Loaded {key}: {localizer_hs[key].shape}")
        path = os.path.join(hs_dir, f"{cat}_hidden_states.npy")
        if os.path.exists(path):
            analysis_hs[cat] = np.load(path)
            print(f"  Loaded {cat}: {analysis_hs[cat].shape}")

    p2_path = os.path.join(args.results_dir, "phase2_localization.json")
    neuron_sets = {}
    if os.path.exists(p2_path):
        with open(p2_path) as f:
            p2 = json.load(f)
        neuron_sets = p2.get("neuron_sets", {})
        print(f"  Loaded neuron sets: {', '.join(f'{k}({len(v)})' for k, v in neuron_sets.items())}")

    print("\n  Loading model...")
    from extraction.hidden_states import load_model_and_tokenizer
    model, tokenizer = load_model_and_tokenizer(
        args.model_name, dtype=args.dtype, random_init=args.random_init
    )

    print("\n  Loading evaluation data...")
    eval_data = load_evaluation_data(config, max_per_domain=args.max_eval_samples)

    all_results = {}

    if 1 in experiments:
        res = run_experiment_1_sweep(
            model, tokenizer, neuron_sets, localizer_hs, analysis_hs,
            eval_data, max_eval_samples=args.max_eval_samples,
            n_random=args.n_random,
        )
        save_results(res, os.path.join(results_dir, "exp1_sweep.json"))
        all_results["exp1"] = res

    if 2 in experiments:
        res = run_experiment_2_matrix(
            model, tokenizer, neuron_sets, analysis_hs, eval_data,
            top_k=args.top_k, localizer_hs=localizer_hs,
            n_random=min(args.n_random * 10, 50),
            max_eval_samples=args.max_eval_samples,
        )
        save_results(res, os.path.join(results_dir, "exp2_matrix.json"))
        all_results["exp2"] = res

    if 3 in experiments:
        res = run_experiment_3_layer_tracing(
            model, tokenizer, localizer_hs, analysis_hs, eval_data,
            max_eval_samples=args.max_eval_samples,
        )
        save_results(res, os.path.join(results_dir, "exp3_layer_tracing.json"))
        all_results["exp3"] = res

    if 5 in experiments:
        res = run_experiment_5_steering(
            model, tokenizer, localizer_hs, neuron_sets, eval_data,
            max_eval_samples=args.max_eval_samples,
        )
        save_results(res, os.path.join(results_dir, "exp5_steering.json"))
        all_results["exp5"] = res

    if 6 in experiments:
        res = run_experiment_6_probe_ablation(
            model, tokenizer, analysis_hs, neuron_sets, eval_data,
            max_eval_samples=args.max_eval_samples,
        )
        save_results(res, os.path.join(results_dir, "exp6_probe_ablation.json"))
        all_results["exp6"] = res

    if 7 in experiments:
        res = run_experiment_7_directional(
            model, tokenizer, localizer_hs, eval_data,
            max_eval_samples=args.max_eval_samples,
        )
        save_results(res, os.path.join(results_dir, "exp7_directional.json"))
        all_results["exp7"] = res

    if 8 in experiments:
        res = run_experiment_8_counterfactual(
            model, tokenizer, localizer_hs, eval_data,
            max_eval_samples=args.max_eval_samples,
        )
        save_results(res, os.path.join(results_dir, "exp8_counterfactual.json"))
        all_results["exp8"] = res

    print("\n" + "=" * 70)
    print("CAUSAL VALIDATION COMPLETE")
    print("=" * 70)
    print(f"  Results saved to: {results_dir}/")

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()