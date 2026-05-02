#!/usr/bin/env python3
"""
MLP Neuron-Level Causal Validation for D3.

Unlike residual stream dims (no privileged basis), MLP neurons after the
gating nonlinearity have a privileged basis — zero means "off".

LLaMA MLP forward:
    intermediate = SiLU(gate_proj(x)) * up_proj(x)   # shape: (batch, seq, 14336)
    output = down_proj(intermediate)                   # shape: (batch, seq, 4096)

Key insight: we hook down_proj to access the intermediate:
  - register_forward_hook on down_proj: input[0] = intermediate (for extraction)
  - register_forward_pre_hook on down_proj: modify input[0] in-place (for ablation)

Experiments:
  Exp M1: MLP neuron localization — t-test on intermediate activations
  Exp M2: MLP ablation sweep — zero-ablate top-k neurons, compare specific vs random
  Exp M3: MLP 4x4 cross-domain matrix — functional dissociation at neuron level
  Exp M4: MLP layer-specific tracing — which layers' neurons matter most?
"""

import os, gc, json, argparse
import numpy as np
from typing import Dict, List, Optional
import torch
from scipy.stats import ttest_ind

def extract_mlp_intermediates(model, tokenizer, texts, layers=None, batch_size=8, max_seq_length=512):
    n_layers = model.config.num_hidden_layers
    target_layers = layers if layers is not None else list(range(n_layers))
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        down_projs = {l: model.model.layers[l].mlp.down_proj for l in target_layers}
    elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        down_projs = {l: model.transformer.h[l].mlp.down_proj for l in target_layers}
    else:
        raise ValueError("Unsupported architecture")
    results = {l: [] for l in target_layers}
    n_batches = (len(texts) + batch_size - 1) // batch_size
    for batch_idx in range(n_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, len(texts))
        batch_texts = texts[start:end]
        inputs = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=max_seq_length)
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        seq_lengths = inputs["attention_mask"].sum(dim=1) - 1
        captured = {}
        handles = []
        for l in target_layers:
            def make_hook(layer_idx):
                def hook_fn(module, inp, output):
                    captured[layer_idx] = inp[0].detach().cpu()
                return hook_fn
            h = down_projs[l].register_forward_hook(make_hook(l))
            handles.append(h)
        with torch.no_grad():
            model(**inputs)
        for h in handles:
            h.remove()
        for l in target_layers:
            if l in captured:
                inter = captured[l]
                batch_results = []
                for i in range(inter.shape[0]):
                    last_pos = seq_lengths[i].item()
                    batch_results.append(inter[i, last_pos, :].numpy())
                results[l].append(np.stack(batch_results, axis=0))
        if (batch_idx + 1) % 20 == 0:
            print(f"    Batch {batch_idx + 1}/{n_batches}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    final = {}
    for l in target_layers:
        if results[l]:
            final[l] = np.concatenate(results[l], axis=0)
    return final

def mlp_neuron_localization(target_intermediates, control_intermediates, top_k_percent=1.0):
    results = {}
    for layer in sorted(target_intermediates.keys()):
        T = target_intermediates[layer]
        C = control_intermediates[layer]
        D = T.shape[1]
        t_vals = np.zeros(D)
        for d in range(D):
            if T[:, d].std() < 1e-10 and C[:, d].std() < 1e-10:
                t_vals[d] = 0.0
                continue
            t_val, _ = ttest_ind(T[:, d], C[:, d], equal_var=False)
            t_vals[d] = t_val
        t_vals = np.nan_to_num(t_vals, nan=0.0, posinf=0.0, neginf=0.0)
        abs_t = np.abs(t_vals)  # # [FIX-ABS-T 2025-04]
        threshold = np.percentile(abs_t, 100 - top_k_percent)
        selected = np.where(abs_t >= threshold)[0].tolist()
        mean_t = float(abs_t[selected].mean()) if selected else 0.0
        max_t = float(abs_t.max())
        results[layer] = {"t_values": t_vals, "selected_neurons": selected,
                          "n_selected": len(selected), "mean_t": mean_t, "max_t": max_t}
    return results

class MLPAblationHook:
    def __init__(self, model):
        self.model = model
        self.handles = []
    def _get_down_projs(self):
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return {i: self.model.model.layers[i].mlp.down_proj for i in range(self.model.config.num_hidden_layers)}
        elif hasattr(self.model, "transformer") and hasattr(self.model.transformer, "h"):
            return {i: self.model.transformer.h[i].mlp.down_proj for i in range(self.model.config.num_hidden_layers)}
        raise ValueError("Unsupported architecture")
    def attach(self, ablation_map):
        self.detach()
        down_projs = self._get_down_projs()
        for layer_idx, neurons in ablation_map.items():
            if not neurons: continue
            neuron_indices = torch.tensor(neurons, dtype=torch.long)
            def make_pre_hook(n_idx):
                def hook_fn(module, inp):
                    x = inp[0]
                    x[:, :, n_idx.to(x.device)] = 0.0
                    return (x,) + inp[1:]
                return hook_fn
            h = down_projs[layer_idx].register_forward_pre_hook(make_pre_hook(neuron_indices))
            self.handles.append(h)
    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []

def compute_loss(model, tokenizer, texts, max_length=512):
    total_loss = 0.0
    n_tokens = 0
    for text in texts:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length).to(next(model.parameters()).device)
        with torch.no_grad():
            outputs = model(**inputs, labels=inputs["input_ids"])
            seq_len = inputs["input_ids"].shape[1]
            total_loss += outputs.loss.item() * seq_len
            n_tokens += seq_len
    return total_loss / n_tokens if n_tokens > 0 else 0.0

def _get_eval_texts(eval_data, domain, max_samples):
    texts = eval_data.get(domain, {}).get("texts", [])
    if not texts:
        items = eval_data.get(domain, {}).get("items", [])
        texts = [it["prompt"] for it in items] if items else []
    return texts[:max_samples]

def load_evaluation_data(config, max_per_domain=200, seed=42):
    try:
        from causal_validation import load_evaluation_data as _load
        return _load(config, max_per_domain, seed)
    except ImportError:
        pass
    from datasets import load_dataset
    import random, csv, glob
    random.seed(seed)
    eval_data = {}
    prompts_cfg = config["prompts"]
    stimuli_dir = config["data"]["language"].get("alkhamissi_stimuli_path", "data/stimuli/language/")
    texts = []
    for csv_path in sorted(glob.glob(os.path.join(stimuli_dir, "langloc_fmri_*.csv"))):
        with open(csv_path) as f:
            reader = csv.reader(f); next(reader)
            for row in reader:
                if row[-1].strip() == "S":
                    words = [w.strip().lower() for w in row[1:-1]]
                    texts.append(prompts_cfg["language"].format(text=" ".join(words)))
    eval_data["language"] = {"texts": texts[:max_per_domain]}
    try:
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        items = []
        for ex in ds:
            choices = ex["choices"]; labels, texts_c = choices["label"], choices["text"]
            if len(labels) < 2: continue
            choice_str = "  ".join(f"{l}) {t}" for l, t in zip(labels, texts_c))
            prompt = f"Answer the following question.\nQuestion: {ex['question']}\n{choice_str}\nYour answer is:"
            items.append({"prompt": prompt, "correct_letter": f" {ex['answerKey']}",
                         "incorrect_letters": [f" {l}" for l in labels if l != ex['answerKey']]})
        random.shuffle(items)
        eval_data["reasoning"] = {"items": items[:max_per_domain]}
    except: eval_data["reasoning"] = {"items": []}
    try:
        ds = load_dataset("google-research-datasets/go_emotions", "simplified", split="test")
        texts = [prompts_cfg["emotion"].format(text=ex["text"]) for ex in ds if len(ex["labels"])==1 and ex["labels"][0]!=27]
        random.shuffle(texts)
        eval_data["emotion"] = {"texts": texts[:max_per_domain]}
    except: eval_data["emotion"] = {"texts": []}
    try:
        ds = load_dataset("facebook/ExploreToM", split="train")
        items = []
        for ex in ds:
            story = ex.get("infilled_story", ex.get("story", ""))
            question, answer = ex.get("question", ""), ex.get("expected_answer", ex.get("answer", ""))
            if story and question and answer:
                items.append({"prompt": f"{story}\nQuestion: {question}\nAnswer:",
                             "correct_token": f" {answer.strip().split()[0]}", "incorrect_tokens": []})
        random.shuffle(items)
        eval_data["tom"] = {"items": items[:max_per_domain], "texts": [it["prompt"] for it in items[:max_per_domain]]}
    except: eval_data["tom"] = {"items": [], "texts": []}
    return eval_data

def run_exp_m1_localization(model, tokenizer, config, localizer_texts, top_k_percent=1.0, batch_size=8):
    print("\n" + "="*70); print("EXP M1: MLP Neuron Localization"); print("="*70)
    categories = ["language", "reasoning", "emotion", "tom"]
    num_layers = model.config.num_hidden_layers
    results = {}
    for cat in categories:
        if cat not in localizer_texts: continue
        target_texts = localizer_texts[cat]["target"]
        control_texts = localizer_texts[cat]["control"]
        if not target_texts or not control_texts: continue
        print(f"\n  {cat}: extracting MLP intermediates...")
        print(f"    target: {len(target_texts)} samples, control: {len(control_texts)} samples")
        target_inter = extract_mlp_intermediates(model, tokenizer, target_texts, batch_size=batch_size)
        control_inter = extract_mlp_intermediates(model, tokenizer, control_texts, batch_size=batch_size)
        loc = mlp_neuron_localization(target_inter, control_inter, top_k_percent)
        cat_results = {}
        for layer in sorted(loc.keys()):
            info = loc[layer]
            cat_results[layer] = {"n_selected": info["n_selected"], "mean_t": info["mean_t"],
                                  "max_t": info["max_t"], "selected_neurons": info["selected_neurons"]}
        peak_layer = max(loc.keys(), key=lambda l: loc[l]["mean_t"])
        print(f"    Peak layer: {peak_layer} (mean t = {loc[peak_layer]['mean_t']:.3f}, max t = {loc[peak_layer]['max_t']:.3f})")
        print(f"    Last layer mean t = {loc[num_layers-1]['mean_t']:.3f}")
        results[cat] = {"per_layer": cat_results, "peak_layer": peak_layer, "peak_mean_t": loc[peak_layer]["mean_t"]}
        del target_inter, control_inter; gc.collect()
    return results

def run_exp_m2_sweep(model, tokenizer, mlp_localization, eval_data, k_values=None, n_random=5, max_eval_samples=100, seed=42):
    print("\n" + "="*70); print("EXP M2: MLP Ablation Sweep (peak layer)"); print("="*70)
    categories = ["language", "reasoning", "emotion", "tom"]
    rng = np.random.RandomState(seed)
    intermediate_size = model.config.intermediate_size
    if k_values is None: k_values = [1, 5, 10, 20, 50, 100, 200, 500]
    print("  Computing baseline...")
    baseline = {}
    for td in categories:
        texts = _get_eval_texts(eval_data, td, max_eval_samples)
        if texts: baseline[td] = compute_loss(model, tokenizer, texts)
    results = {}
    for ablate_domain in categories:
        if ablate_domain not in mlp_localization: continue
        peak_layer = mlp_localization[ablate_domain]["peak_layer"]
        selected = mlp_localization[ablate_domain]["per_layer"][peak_layer]["selected_neurons"]
        print(f"\n  --- {ablate_domain} (peak layer {peak_layer}, {len(selected)} selective neurons) ---")
        results[ablate_domain] = {"peak_layer": peak_layer, "baseline": baseline}
        for k in k_values:
            if k > intermediate_size // 2: continue
            print(f"  k={k}...")
            neurons_specific = selected[:k] if k <= len(selected) else selected
            hook = MLPAblationHook(model); hook.attach({peak_layer: neurons_specific})
            specific = {}
            for td in categories:
                texts = _get_eval_texts(eval_data, td, max_eval_samples)
                if texts: specific[td] = compute_loss(model, tokenizer, texts)
            hook.detach()
            random_runs = []
            for r in range(n_random):
                rand_neurons = rng.choice(intermediate_size, k, replace=False).tolist()
                hook_r = MLPAblationHook(model); hook_r.attach({peak_layer: rand_neurons})
                rand_result = {}
                for td in categories:
                    texts = _get_eval_texts(eval_data, td, max_eval_samples)
                    if texts: rand_result[td] = compute_loss(model, tokenizer, texts)
                hook_r.detach()
                random_runs.append(rand_result)
            for td in categories:
                if td in specific and td in baseline:
                    sp = specific[td] - baseline[td]
                    rand_losses = [r[td] - baseline[td] for r in random_runs if td in r]
                    rd = np.mean(rand_losses) if rand_losses else 0
                    marker = " <-" if td == ablate_domain else ""
                    print(f"    test={td}: specific={sp:+.4f}, random={rd:+.4f}{marker}")
            results[ablate_domain][f"k_{k}"] = {
                "specific": {td: specific.get(td,0)-baseline.get(td,0) for td in categories if td in specific},
                "random_mean": {td: float(np.mean([r[td]-baseline[td] for r in random_runs if td in r])) for td in categories if td in baseline},
            }
    return results

def run_exp_m3_matrix(model, tokenizer, mlp_localization, eval_data, top_k=100, n_random=20, max_eval_samples=100, seed=42):
    print("\n" + "="*70); print("EXP M3: MLP 4x4 Cross-Domain Matrix"); print("="*70)
    categories = ["language", "reasoning", "emotion", "tom"]
    rng = np.random.RandomState(seed)
    intermediate_size = model.config.intermediate_size
    print("  Computing baseline...")
    baseline = {}
    for td in categories:
        texts = _get_eval_texts(eval_data, td, max_eval_samples)
        if texts: baseline[td] = compute_loss(model, tokenizer, texts)
    matrix = {}
    for ablate_domain in categories:
        if ablate_domain not in mlp_localization: continue
        peak_layer = mlp_localization[ablate_domain]["peak_layer"]
        selected = mlp_localization[ablate_domain]["per_layer"][peak_layer]["selected_neurons"]
        neurons = selected[:top_k]
        print(f"\n  Ablating {ablate_domain} (layer {peak_layer}, {len(neurons)} neurons)...")
        hook = MLPAblationHook(model); hook.attach({peak_layer: neurons})
        row = {}
        for td in categories:
            texts = _get_eval_texts(eval_data, td, max_eval_samples)
            if not texts: continue
            loss = compute_loss(model, tokenizer, texts)
            drop = loss - baseline.get(td, loss)
            row[td] = {"loss_increase": drop, "baseline": baseline.get(td,0), "ablated": loss}
            marker = " <-" if td == ablate_domain else ""
            print(f"    -> test {td}: dloss = {drop:+.4f}{marker}")
        hook.detach()
        matrix[ablate_domain] = row
    print(f"\n  Null distribution ({n_random} random ablations)...")
    null_drops = {td: [] for td in categories}
    for r in range(n_random):
        rand_layer = rng.randint(0, model.config.num_hidden_layers)
        rand_neurons = rng.choice(intermediate_size, top_k, replace=False).tolist()
        hook_r = MLPAblationHook(model); hook_r.attach({rand_layer: rand_neurons})
        for td in categories:
            texts = _get_eval_texts(eval_data, td, max_eval_samples)
            if texts:
                loss = compute_loss(model, tokenizer, texts)
                null_drops[td].append(loss - baseline.get(td, loss))
        hook_r.detach()
        if (r+1) % 10 == 0: print(f"    {r+1}/{n_random}")
    for ad in matrix:
        for td in matrix[ad]:
            observed = matrix[ad][td]["loss_increase"]
            null = null_drops.get(td, [])
            if null: matrix[ad][td]["p_value"] = float(np.mean(np.array(null) >= observed))
    print("\n  4x4 MLP Matrix (loss increase):")
    header = f"{'':>12s} |" + "".join(f" {td[:6]:>8s}" for td in categories)
    print(f"  {header}"); print(f"  {'-'*12}-+-{'-'*40}")
    for ad in categories:
        if ad not in matrix: continue
        row_str = f"  abl_{ad[:6]:>6s} |"
        for td in categories:
            if td in matrix[ad]:
                v = matrix[ad][td]["loss_increase"]; p = matrix[ad][td].get("p_value", 1.0)
                star = "*" if p < 0.05 else " "; row_str += f" {v:+.4f}{star}"
            else: row_str += f" {'N/A':>8s}"
        print(row_str)
    return {"matrix": matrix, "baseline": baseline}

def run_exp_m4_layer_tracing(model, tokenizer, mlp_localization, eval_data, top_k=100, max_eval_samples=100):
    print("\n" + "="*70); print("EXP M4: MLP Layer-Specific Tracing"); print("="*70)
    categories = ["language", "reasoning", "emotion", "tom"]
    num_layers = model.config.num_hidden_layers
    baseline = {}
    for td in categories:
        texts = _get_eval_texts(eval_data, td, max_eval_samples)
        if texts: baseline[td] = compute_loss(model, tokenizer, texts)
    results = {}
    for ablate_domain in categories:
        if ablate_domain not in mlp_localization: continue
        print(f"\n  {ablate_domain}: tracing across {num_layers} layers...")
        layer_effects = {}
        for layer in range(num_layers):
            if layer not in mlp_localization[ablate_domain]["per_layer"]: continue
            neurons = mlp_localization[ablate_domain]["per_layer"][layer]["selected_neurons"][:top_k]
            if not neurons: continue
            hook = MLPAblationHook(model); hook.attach({layer: neurons})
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
                print(f"    layer {layer:2d}: dloss({ablate_domain})={same:+.4f}")
        peak = max(layer_effects.keys(), key=lambda l: layer_effects[l].get(ablate_domain, 0)) if layer_effects else -1
        results[ablate_domain] = {"layer_effects": layer_effects, "peak_layer": peak}
    return results

def save_results(results, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    def convert(obj):
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, (np.bool_,)): return bool(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (tuple, set)): return list(obj)
        return obj
    def deep(d):
        if isinstance(d, dict): return {str(k): deep(v) for k, v in d.items()}
        if isinstance(d, list): return [deep(v) for v in d]
        return convert(d)
    with open(path, "w") as f: json.dump(deep(results), f, indent=2)
    print(f"  Saved: {path}")

def main():
    parser = argparse.ArgumentParser(description="MLP Neuron-Level Causal Validation")
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--results-dir", type=str, required=True)
    parser.add_argument("--model-name", type=str, default="meta-llama/Llama-3.1-8B")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--experiments", type=str, default="M1,M2,M3,M4")
    parser.add_argument("--max-eval-samples", type=int, default=100)
    parser.add_argument("--top-k-neurons", type=int, default=100)
    parser.add_argument("--n-random", type=int, default=5)
    parser.add_argument("--random-init", action="store_true")
    parser.add_argument("--dtype", type=str, default="float16")
    args = parser.parse_args()
    import yaml
    if args.config:
        with open(args.config) as f: config = yaml.safe_load(f)
    else:
        config = {"data": {"language": {"alkhamissi_stimuli_path": "data/stimuli/language/"}},
                  "prompts": {"language": 'Read the following sentence: "{text}"', "emotion": 'Read the following text: "{text}"'}}
    experiments = [x.strip() for x in args.experiments.split(",")]
    results_dir = os.path.join(args.results_dir, "mlp_causal")
    os.makedirs(results_dir, exist_ok=True)
    print("="*70); print("D3 MLP Neuron-Level Causal Validation"); print("="*70)
    print(f"  Model: {args.model_name}"); print(f"  Experiments: {experiments}")
    print("\n  Loading model...")
    from extraction.hidden_states import load_model_and_tokenizer
    model, tokenizer = load_model_and_tokenizer(args.model_name, dtype=args.dtype, random_init=args.random_init)
    print(f"  intermediate_size: {model.config.intermediate_size}")
    print("\n  Loading localizer data...")
    from data.loaders import load_all_localizer_data
    loc_data = load_all_localizer_data(config, debug=False)
    localizer_texts = {}
    for cat in ["language", "reasoning", "emotion", "tom"]:
        if cat in loc_data:
            target_samples, control_samples = loc_data[cat]
            localizer_texts[cat] = {"target": [s["text"] for s in target_samples], "control": [s["text"] for s in control_samples]}
            print(f"    {cat}: {len(target_samples)} target, {len(control_samples)} control")
    print("\n  Loading evaluation data...")
    eval_data = load_evaluation_data(config, max_per_domain=args.max_eval_samples)
    all_results = {}
    mlp_loc = None
    if "M1" in experiments:
        mlp_loc = run_exp_m1_localization(model, tokenizer, config, localizer_texts, top_k_percent=1.0)
        save_loc = {}
        for cat, info in mlp_loc.items():
            save_loc[cat] = {"peak_layer": info["peak_layer"], "peak_mean_t": info["peak_mean_t"],
                             "per_layer": {l: {k: v for k, v in d.items() if k != "t_values"} for l, d in info["per_layer"].items()}}
        save_results(save_loc, os.path.join(results_dir, "exp_m1_localization.json"))
        all_results["M1"] = save_loc
    if mlp_loc is None:
        m1_path = os.path.join(results_dir, "exp_m1_localization.json")
        if os.path.exists(m1_path):
            with open(m1_path) as f: mlp_loc = json.load(f)
            for cat in mlp_loc:
                mlp_loc[cat]["peak_layer"] = int(mlp_loc[cat]["peak_layer"])
                mlp_loc[cat]["per_layer"] = {int(k): v for k, v in mlp_loc[cat]["per_layer"].items()}
            print("  Loaded previous M1 results")
        else:
            print("  [ERROR] Need M1 results first."); return
    if "M2" in experiments:
        res = run_exp_m2_sweep(model, tokenizer, mlp_loc, eval_data, n_random=args.n_random, max_eval_samples=args.max_eval_samples)
        save_results(res, os.path.join(results_dir, "exp_m2_sweep.json")); all_results["M2"] = res
    if "M3" in experiments:
        res = run_exp_m3_matrix(model, tokenizer, mlp_loc, eval_data, top_k=args.top_k_neurons,
                                n_random=min(args.n_random*4, 20), max_eval_samples=args.max_eval_samples)
        save_results(res, os.path.join(results_dir, "exp_m3_matrix.json")); all_results["M3"] = res
    if "M4" in experiments:
        res = run_exp_m4_layer_tracing(model, tokenizer, mlp_loc, eval_data, top_k=args.top_k_neurons, max_eval_samples=args.max_eval_samples)
        save_results(res, os.path.join(results_dir, "exp_m4_layer_tracing.json")); all_results["M4"] = res
    print("\n" + "="*70); print("MLP CAUSAL VALIDATION COMPLETE"); print("="*70); print(f"  Results: {results_dir}/")
    del model, tokenizer; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

if __name__ == "__main__":
    main()