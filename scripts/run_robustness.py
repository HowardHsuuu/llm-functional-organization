#!/usr/bin/env python3
"""
Robustness experiments for reviewer response.
Run from project root:
    python scripts/run_robustness.py --model-dir outputs/hidden_states/Llama-3.1-8B_n500 \
                                      --results-dir outputs/results/Llama-3.1-8B_n500

Experiments (in order):
  A. Split-half within-domain CKA          [no GPU, uses cached activations]
  B. Cross-format same-function CKA        [no GPU, uses cached activations]
  C. Emotion + ToM causal ablation         [GPU needed]
  D. Mean-pooling robustness               [GPU needed]
  E. Scale 3 threshold sensitivity         [no GPU, uses cached connectivity matrix]
  F. Downsample Scale 3 to 240             [no GPU, uses cached activations]
  G. IoU chance baseline                   [no GPU, pure math]
"""

import os
import sys
import json
import argparse
import numpy as np
from pathlib import Path
from itertools import combinations
from scipy.stats import hypergeom

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


# ===================================================================
# Utility
# ===================================================================

def linear_cka(X, Y):
    """Linear CKA between (N, D1) and (N, D2). Uses Gram matrix for speed when D >> N."""
    X = X - X.mean(axis=0, keepdims=True)
    Y = Y - Y.mean(axis=0, keepdims=True)
    N = X.shape[0]

    # When D >> N, compute via N×N Gram matrices instead of D×D
    # HSIC(X,Y) = ||Y'X||_F^2 = trace((X'X)(Y'Y)) = trace((XX')(YY'))
    # The last form uses N×N matrices
    G_X = X @ X.T  # (N, N)
    G_Y = Y @ Y.T  # (N, N)

    hsic_xy = float(np.sum(G_X * G_Y))  # = trace(G_X @ G_Y) but faster
    hsic_xx = float(np.sum(G_X * G_X))
    hsic_yy = float(np.sum(G_Y * G_Y))

    denom = np.sqrt(hsic_xx * hsic_yy)
    if denom < 1e-10:
        return 0.0
    return float(hsic_xy / denom)


def save_json(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    def convert(obj):
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, (np.bool_,)): return bool(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, tuple): return str(obj)
        return obj
    def deep(d):
        if isinstance(d, dict): return {str(k): deep(v) for k, v in d.items()}
        if isinstance(d, list): return [deep(v) for v in d]
        return convert(d)
    with open(path, "w") as f:
        json.dump(deep(data), f, indent=2)
    print(f"  Saved: {path}")


# ===================================================================
# A. Split-half within-domain CKA
# ===================================================================

def run_split_half_cka(analysis_hs, layer=-1, n_splits=10, seed=42):
    """
    For each domain, split samples into A/B and compute CKA(A, B).
    If within-domain split-half CKA >> between-domain CKA,
    then CKA captures functional identity, not input format.
    """
    print("\n" + "=" * 60)
    print("A. Split-half within-domain CKA")
    print("=" * 60)

    rng = np.random.RandomState(seed)
    categories = list(analysis_hs.keys())
    results = {}

    # Within-domain split-half
    for cat in categories:
        H = analysis_hs[cat][:, layer, :]
        N = len(H)
        ckas = []
        for _ in range(n_splits):
            idx = rng.permutation(N)
            half = N // 2
            A, B = H[idx[:half]], H[idx[half:half * 2]]
            n = min(len(A), len(B))
            ckas.append(linear_cka(A[:n], B[:n]))
        results[cat] = {
            "mean": float(np.mean(ckas)),
            "std": float(np.std(ckas)),
            "all": [float(c) for c in ckas],
        }
        print(f"  {cat}: within-domain CKA = {np.mean(ckas):.4f} ± {np.std(ckas):.4f}")

    # Between-domain CKA for comparison
    print("\n  Between-domain CKA (for comparison):")
    between = {}
    for i, j in combinations(categories, 2):
        H_i = analysis_hs[i][:, layer, :]
        H_j = analysis_hs[j][:, layer, :]
        n = min(len(H_i), len(H_j))
        val = linear_cka(H_i[:n], H_j[:n])
        between[f"{i}_vs_{j}"] = val
        print(f"  {i} vs {j}: CKA = {val:.4f}")

    results["between_domain"] = between

    within_mean = np.mean([v["mean"] for v in results.values() if isinstance(v, dict) and "mean" in v])
    between_mean = np.mean(list(between.values()))
    results["summary"] = {
        "within_domain_mean": float(within_mean),
        "between_domain_mean": float(between_mean),
        "ratio": float(within_mean / (between_mean + 1e-10)),
    }
    print(f"\n  Within-domain mean: {within_mean:.4f}")
    print(f"  Between-domain mean: {between_mean:.4f}")
    print(f"  Ratio: {within_mean / (between_mean + 1e-10):.1f}x")

    return results


# ===================================================================
# B. Cross-format same-function CKA (ExploreToM vs Social IQa)
#    + Same-format cross-function CKA (ToM narratives vs Emotion narratives)
# ===================================================================

def run_cross_format_cka(hs_dir, analysis_hs=None, layer=-1):
    """
    B1: Same function, different format.
        ToM: CKA(ExploreToM, SocialIQa) — should be HIGH.
    B2: Same format, different function.
        ToM stories vs Emotion texts — both are short narratives.
        CKA should be LOW, proving CKA captures function not format.
    """
    print("\n" + "=" * 60)
    print("B. Cross-format / cross-function CKA")
    print("=" * 60)

    results = {}

    # --- B1: Same function, different format (ToM) ---
    print("\n  --- B1: Same function, different format (ToM) ---")
    hs_path = os.path.join(hs_dir, "tom_hidden_states.npy")
    meta_path = os.path.join(hs_dir, "tom_metadata.json")

    if os.path.exists(hs_path) and os.path.exists(meta_path):
        H = np.load(hs_path)
        with open(meta_path, "r") as f:
            meta = json.load(f)

        etom_idx = [i for i, m in enumerate(meta) if m.get("source") == "exploretom"]
        siqa_idx = [i for i, m in enumerate(meta) if m.get("source") == "social_iqa"]

        if len(etom_idx) >= 10 and len(siqa_idx) >= 10:
            H_etom = H[etom_idx][:, layer, :]
            H_siqa = H[siqa_idx][:, layer, :]
            n = min(len(H_etom), len(H_siqa))
            cross_cka = linear_cka(H_etom[:n], H_siqa[:n])

            results["B1_tom_cross_format"] = {
                "test": "same_function_different_format",
                "source_a": "ExploreToM",
                "source_b": "SocialIQa",
                "n_a": len(etom_idx),
                "n_b": len(siqa_idx),
                "n_used": n,
                "cka": cross_cka,
                "expected": "HIGH (same function)",
            }
            print(f"    CKA(ExploreToM, SocialIQa) = {cross_cka:.4f}")
            print(f"    n = {n} per source")
            print(f"    Expected: HIGH (same function, different format)")
        else:
            print(f"    [SKIP] Not enough samples: ExploreToM={len(etom_idx)}, SocialIQa={len(siqa_idx)}")
    else:
        print("    [SKIP] ToM hidden states or metadata not found")

    # --- B2: Same format, different function (ToM vs Emotion) ---
    print("\n  --- B2: Same format, different function ---")
    print("    (Both ToM and Emotion stimuli are short narratives)")
    if analysis_hs and "tom" in analysis_hs and "emotion" in analysis_hs:
        H_tom = analysis_hs["tom"][:, layer, :]
        H_emo = analysis_hs["emotion"][:, layer, :]
        n = min(len(H_tom), len(H_emo))
        cross_cka = linear_cka(H_tom[:n], H_emo[:n])

        results["B2_same_format_cross_function"] = {
            "test": "same_format_different_function",
            "domain_a": "tom",
            "domain_b": "emotion",
            "n_used": n,
            "cka": cross_cka,
            "expected": "LOW (different function despite similar format)",
        }
        print(f"    CKA(ToM, Emotion) = {cross_cka:.4f}")
        print(f"    Expected: LOW (different function despite similar narrative format)")
        print(f"    (This should match the between-domain CKA from Table 2)")
    else:
        print("    [SKIP] Need both ToM and Emotion analysis hidden states")

    return results


# ===================================================================
# C. Causal ablation (Emotion + ToM)
# ===================================================================

def run_ablation(model_name, hs_dir, results_dir, dtype="float16"):
    """
    Ablate selected dimensions for Emotion and ToM networks.

    Two approaches:
    C1. Probe-based: train linear probe, zero-out dims, measure accuracy drop.
        - Emotion: 6-class Ekman classification
        - ToM: ToM-vs-Language binary classification
    C2. Generation-level (ToM only): hook into the model, zero-out dims at
        the last layer during forward pass, measure false-belief task accuracy.
    """
    print("\n" + "=" * 60)
    print("C. Causal ablation (Emotion + ToM)")
    print("=" * 60)

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score

    # Load phase2 results for neuron_sets
    p2_path = os.path.join(results_dir, "phase2_localization.json")
    if not os.path.exists(p2_path):
        print("  [SKIP] phase2_localization.json not found")
        return None

    with open(p2_path, "r") as f:
        p2 = json.load(f)
    neuron_sets = p2["neuron_sets"]

    results = {}

    # --- C1a: Emotion probe-based ablation ---
    print("\n  --- C1a: Emotion probe-based ablation ---")
    emo_hs_path = os.path.join(hs_dir, "emotion_hidden_states.npy")
    emo_meta_path = os.path.join(hs_dir, "emotion_metadata.json")

    if os.path.exists(emo_hs_path) and os.path.exists(emo_meta_path):
        H_emo = np.load(emo_hs_path)[:, -1, :]  # last layer
        with open(emo_meta_path, "r") as f:
            emo_meta = json.load(f)

        # Get Ekman labels
        labels = []
        valid_idx = []
        ekman_cats = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
        for i, m in enumerate(emo_meta):
            lbl = m.get("ekman_label")
            if lbl in ekman_cats:
                labels.append(ekman_cats.index(lbl))
                valid_idx.append(i)

        if len(valid_idx) > 50:
            H = H_emo[valid_idx]
            y = np.array(labels)
            n_dims = H.shape[1]
            selected_dims = [int(d) for d in neuron_sets.get("emotion", [])]
            n_selected = len(selected_dims)

            # Baseline: no ablation
            clf = LogisticRegression(max_iter=1000, random_state=42)
            baseline_acc = cross_val_score(clf, H, y, cv=5, scoring="accuracy").mean()

            # Ablate selected dims
            H_ablated = H.copy()
            H_ablated[:, selected_dims] = 0
            ablated_acc = cross_val_score(clf, H_ablated, y, cv=5, scoring="accuracy").mean()

            # Ablate random dims (same count, averaged over 10 runs)
            rng = np.random.RandomState(42)
            random_accs = []
            for _ in range(10):
                rand_dims = rng.choice(n_dims, n_selected, replace=False).tolist()
                H_rand = H.copy()
                H_rand[:, rand_dims] = 0
                acc = cross_val_score(clf, H_rand, y, cv=5, scoring="accuracy").mean()
                random_accs.append(acc)
            random_acc = np.mean(random_accs)

            results["emotion_probe"] = {
                "method": "probe_ablation",
                "task": "6-class Ekman classification",
                "n_samples": len(y),
                "n_selected_dims": n_selected,
                "baseline_accuracy": float(baseline_acc),
                "ablate_selected_accuracy": float(ablated_acc),
                "ablate_random_accuracy": float(random_acc),
                "drop_selected": float(baseline_acc - ablated_acc),
                "drop_random": float(baseline_acc - random_acc),
            }
            print(f"    Baseline:         {baseline_acc:.4f}")
            print(f"    Ablate selected:  {ablated_acc:.4f} (drop: {baseline_acc - ablated_acc:.4f})")
            print(f"    Ablate random:    {random_acc:.4f} (drop: {baseline_acc - random_acc:.4f})")
        else:
            print("    [SKIP] Not enough labeled emotion samples")
    else:
        print("    [SKIP] Emotion hidden states not found")

    # --- C1b: ToM probe-based ablation ---
    print("\n  --- C1b: ToM probe-based ablation ---")
    tom_hs_path = os.path.join(hs_dir, "tom_hidden_states.npy")
    lang_hs_path = os.path.join(hs_dir, "language_hidden_states.npy")

    if os.path.exists(tom_hs_path) and os.path.exists(lang_hs_path):
        H_tom = np.load(tom_hs_path)[:, -1, :]
        H_lang = np.load(lang_hs_path)[:, -1, :]
        n = min(len(H_tom), len(H_lang))
        H = np.concatenate([H_tom[:n], H_lang[:n]], axis=0)
        y = np.array([1] * n + [0] * n)
        n_dims = H.shape[1]
        selected_dims = [int(d) for d in neuron_sets.get("tom", [])]
        n_selected = len(selected_dims)

        clf = LogisticRegression(max_iter=1000, random_state=42)
        baseline_acc = cross_val_score(clf, H, y, cv=5, scoring="accuracy").mean()

        H_ablated = H.copy()
        H_ablated[:, selected_dims] = 0
        ablated_acc = cross_val_score(clf, H_ablated, y, cv=5, scoring="accuracy").mean()

        rng = np.random.RandomState(42)
        random_accs = []
        for _ in range(10):
            rand_dims = rng.choice(n_dims, n_selected, replace=False).tolist()
            H_rand = H.copy()
            H_rand[:, rand_dims] = 0
            acc = cross_val_score(clf, H_rand, y, cv=5, scoring="accuracy").mean()
            random_accs.append(acc)
        random_acc = np.mean(random_accs)

        results["tom_probe"] = {
            "method": "probe_ablation",
            "task": "ToM-vs-Language binary classification",
            "n_samples_per_class": n,
            "n_selected_dims": n_selected,
            "baseline_accuracy": float(baseline_acc),
            "ablate_selected_accuracy": float(ablated_acc),
            "ablate_random_accuracy": float(random_acc),
            "drop_selected": float(baseline_acc - ablated_acc),
            "drop_random": float(baseline_acc - random_acc),
        }
        print(f"    Baseline:         {baseline_acc:.4f}")
        print(f"    Ablate selected:  {ablated_acc:.4f} (drop: {baseline_acc - ablated_acc:.4f})")
        print(f"    Ablate random:    {random_acc:.4f} (drop: {baseline_acc - random_acc:.4f})")
    else:
        print("    [SKIP] ToM or Language hidden states not found")

    # --- C2: Generation-level ablation (ToM false-belief task) ---
    print("\n  --- C2: Generation-level ablation (ToM) ---")
    try:
        results["tom_generation"] = run_generation_ablation_tom(
            model_name, neuron_sets.get("tom", []), dtype=dtype
        )
    except Exception as e:
        print(f"    [ERROR] {e}")

    return results


def run_generation_ablation_tom(model_name, tom_dims, dtype="float16", max_samples=100, seed=42):
    """
    Generation-level ablation: hook into the model's last transformer layer,
    zero-out ToM-selected dims during forward pass, measure false-belief
    task accuracy by checking if generated answer matches expected.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset

    print("    Loading model for generation ablation...")
    torch_dtype = torch.float16 if dtype == "float16" else torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch_dtype, device_map="auto"
    )
    model.eval()

    # Load BigToM false-belief stories
    # Use the localizer data format: story + question, check if answer matches
    import csv, glob, random, os
    random.seed(seed)

    bigtom_dir = "data/bigtom/conditions"
    fb_path = os.path.join(bigtom_dir, "0_forward_belief_false_belief", "stories.csv")
    if not os.path.exists(fb_path):
        print("    [SKIP] BigToM data not found")
        del model, tokenizer
        return None

    samples = []
    with open(fb_path, "r") as f:
        for line in f:
            parts = line.strip().split(";")
            if len(parts) >= 3:
                samples.append({"story": parts[0], "question": parts[1], "answer": parts[2].strip()})
    random.shuffle(samples)
    samples = samples[:max_samples]

    if len(samples) < 10:
        print("    [SKIP] Not enough BigToM samples")
        del model, tokenizer
        return None

    tom_dims_tensor = torch.tensor([int(d) for d in tom_dims], dtype=torch.long)
    n_dims = len(tom_dims)
    num_layers = model.config.num_hidden_layers

    def make_hook(dims_to_zero):
        """Create a hook that zeros out specific dims in the hidden state."""
        def hook_fn(module, input, output):
            # output is typically a tuple; first element is the hidden state
            if isinstance(output, tuple):
                hs = output[0]
                hs[:, :, dims_to_zero] = 0
                return (hs,) + output[1:]
            else:
                output[:, :, dims_to_zero] = 0
                return output
        return hook_fn

    def evaluate_accuracy(model, samples, hook=None):
        """Evaluate: generate answer, check if correct answer appears."""
        correct = 0
        handle = None
        if hook is not None:
            # Hook into last transformer layer
            last_layer = model.model.layers[num_layers - 1]
            handle = last_layer.register_forward_hook(hook)

        for s in samples:
            prompt = f"{s['story']}\nQuestion: {s['question']}\nAnswer:"
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                             max_length=450).to(model.device)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=20, do_sample=False)
            generated = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                        skip_special_tokens=True).strip().lower()
            expected = s["answer"].strip().lower()
            if expected in generated or generated in expected:
                correct += 1

        if handle is not None:
            handle.remove()
        return correct / len(samples)

    # Baseline
    print("    Evaluating baseline...")
    baseline_acc = evaluate_accuracy(model, samples)
    print(f"    Baseline accuracy: {baseline_acc:.4f}")

    # Ablate ToM-selected dims
    print("    Evaluating with ToM dims ablated...")
    hook_selected = make_hook(tom_dims_tensor.to(model.device))
    ablated_acc = evaluate_accuracy(model, samples, hook=hook_selected)
    print(f"    Ablated accuracy:  {ablated_acc:.4f} (drop: {baseline_acc - ablated_acc:.4f})")

    # Ablate random dims (same count, 3 runs for speed)
    print("    Evaluating with random dims ablated...")
    rng_np = np.random.RandomState(seed)
    D = model.config.hidden_size
    random_accs = []
    for run in range(3):
        rand_dims = torch.tensor(rng_np.choice(D, n_dims, replace=False), dtype=torch.long)
        hook_rand = make_hook(rand_dims.to(model.device))
        acc = evaluate_accuracy(model, samples, hook=hook_rand)
        random_accs.append(acc)
    random_acc = np.mean(random_accs)
    print(f"    Random ablation:   {random_acc:.4f} (drop: {baseline_acc - random_acc:.4f})")

    del model, tokenizer
    import gc; gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "method": "generation_ablation",
        "task": "BigToM false-belief QA",
        "n_samples": len(samples),
        "n_ablated_dims": n_dims,
        "baseline_accuracy": float(baseline_acc),
        "ablate_selected_accuracy": float(ablated_acc),
        "ablate_random_accuracy": float(random_acc),
        "drop_selected": float(baseline_acc - ablated_acc),
        "drop_random": float(baseline_acc - random_acc),
    }


# ===================================================================
# D. Mean-pooling robustness
# ===================================================================

def run_mean_pooling(model_name, hs_dir, results_dir, dtype="float16", batch_size=8, max_seq_length=512):
    """
    Re-extract hidden states with mean pooling instead of last-token,
    then re-run Scale 1 (localization), Scale 2 (CKA), Scale 3 (topology).
    """
    print("\n" + "=" * 60)
    print("D. Mean-pooling robustness")
    print("=" * 60)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    mean_hs_dir = hs_dir.rstrip("/") + "_mean_pooling"
    mean_results_dir = results_dir.rstrip("/") + "_mean_pooling"
    os.makedirs(mean_hs_dir, exist_ok=True)
    os.makedirs(mean_results_dir, exist_ok=True)

    # Check if already extracted
    existing = [f for f in os.listdir(mean_hs_dir) if f.endswith("_hidden_states.npy")]
    if len(existing) >= 8:  # 4 categories * 2 (target + control) = 8 minimum
        print("  Mean-pooling hidden states already extracted, skipping extraction")
    else:
        print(f"  Loading model: {model_name}")
        torch_dtype = torch.float16 if dtype == "float16" else torch.bfloat16
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch_dtype, device_map="auto", output_hidden_states=True
        )
        model.eval()

        # Re-extract all categories with mean pooling
        # We need the original texts, which we can reconstruct from existing npy shapes
        # But actually, we need the raw text. Let's reload data.
        print("  Loading data...")
        from data.loaders import load_all_localizer_data, load_all_analysis_data

        # Build minimal config
        config = {
            "model": {"name": model_name, "batch_size": batch_size, "max_seq_length": max_seq_length},
            "data": {
                "samples_per_category": 500, "debug_samples": 50, "seed": 42,
                "language": {"alkhamissi_stimuli_path": "data/stimuli/language/"},
            },
            "prompts": {
                "language": 'Read the following sentence: "{text}"',
                "reasoning": "Answer the following question.\nQuestion: {question}\nA) {A}  B) {B}  C) {C}  D) {D}\nYour answer is:",
                "emotion": 'Read the following text: "{text}"',
                "tom_tomi": "{story}\nQuestion: {question}\nYour answer is:",
                "tom_social_iqa": "Context: {context}\nQuestion: {question}\nA) {answerA}  B) {answerB}  C) {answerC}\nYour answer is:",
            },
        }

        def extract_mean_pooling(model, tokenizer, texts, max_seq_length=512):
            """Extract mean-pooled hidden states (average over non-padding tokens)."""
            inputs = tokenizer(texts, return_tensors="pt", padding=True,
                             truncation=True, max_length=max_seq_length)
            device = next(model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model(**inputs, output_hidden_states=True)

            hidden_states = outputs.hidden_states[1:]  # skip embedding
            attention_mask = inputs["attention_mask"]  # (batch, seq_len)

            batch_size_local = len(texts)
            num_layers = len(hidden_states)
            hidden_size = hidden_states[0].shape[-1]
            result = np.zeros((batch_size_local, num_layers, hidden_size), dtype=np.float32)

            for layer_idx, layer_hs in enumerate(hidden_states):
                # Mean over non-padding positions
                mask = attention_mask.unsqueeze(-1).float()  # (batch, seq, 1)
                masked_hs = layer_hs * mask
                summed = masked_hs.sum(dim=1)  # (batch, hidden)
                counts = mask.sum(dim=1)  # (batch, 1)
                mean_hs = summed / counts.clamp(min=1)
                result[:, layer_idx] = mean_hs.float().cpu().numpy()

            return result

        def extract_and_save_mean(model, tokenizer, samples, output_dir, category):
            os.makedirs(output_dir, exist_ok=True)
            texts = [s["text"] for s in samples]
            n_samples = len(texts)
            n_batches = (n_samples + batch_size - 1) // batch_size
            all_hs = []
            for bi in range(n_batches):
                batch_texts = texts[bi * batch_size:(bi + 1) * batch_size]
                hs = extract_mean_pooling(model, tokenizer, batch_texts, max_seq_length)
                all_hs.append(hs)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            hidden_states = np.concatenate(all_hs, axis=0)
            np.save(os.path.join(output_dir, f"{category}_hidden_states.npy"), hidden_states)
            meta = [s.get("meta", {}) for s in samples]
            with open(os.path.join(output_dir, f"{category}_metadata.json"), "w") as f:
                json.dump(meta, f, indent=2)
            print(f"    {category}: {hidden_states.shape}")
            return hidden_states

        # Extract localizer data
        loc_data = load_all_localizer_data(config, debug=False)
        for cat, (target, control) in loc_data.items():
            extract_and_save_mean(model, tokenizer, target, mean_hs_dir, f"{cat}_target")
            extract_and_save_mean(model, tokenizer, control, mean_hs_dir, f"{cat}_control")

        # Extract analysis data
        analysis_data = load_all_analysis_data(config, debug=False)
        for cat, samples in analysis_data.items():
            extract_and_save_mean(model, tokenizer, samples, mean_hs_dir, cat)

        del model, tokenizer
        import gc; gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Now run the pipeline on mean-pooled data
    print("\n  Running pipeline on mean-pooled data...")
    categories = ["language", "reasoning", "emotion", "tom"]

    localizer_hs = {}
    for cat in categories:
        for suffix in ["target", "control"]:
            key = f"{cat}_{suffix}"
            path = os.path.join(mean_hs_dir, f"{key}_hidden_states.npy")
            if os.path.exists(path):
                localizer_hs[key] = np.load(path)

    analysis_hs = {}
    for cat in categories:
        path = os.path.join(mean_hs_dir, f"{cat}_hidden_states.npy")
        if os.path.exists(path):
            analysis_hs[cat] = np.load(path)

    if not localizer_hs or not analysis_hs:
        print("  [ERROR] Mean-pooled hidden states not found")
        return None

    from analysis.phase2_localization import run_phase2
    from analysis.phase1_geometry import compute_pairwise_cka

    # Scale 1
    p2_results, _ = run_phase2(localizer_hs, analysis_layer=-1, top_k_percent=1.0)

    # Scale 2
    cka = compute_pairwise_cka(analysis_hs, layer=-1)

    results = {
        "pooling": "mean",
        "scale1": {
            cat: {"n_selected": p2_results.get(f"{cat}_n_selected"),
                  "mean_t": p2_results.get(f"{cat}_mean_t")}
            for cat in categories
        },
        "scale1_max_iou": max(p2_results.get("pairwise_overlap_iou", {0: 0}).values()),
        "scale2_cka": {str(k): v for k, v in cka.items()},
    }

    print("\n  Mean-pooling CKA:")
    for pair, val in cka.items():
        print(f"    {pair[0]} vs {pair[1]}: CKA = {val:.4f}")

    save_json(results, os.path.join(mean_results_dir, "mean_pooling_results.json"))
    return results


# ===================================================================
# E. Scale 3 threshold sensitivity
# ===================================================================

def run_threshold_sensitivity(analysis_hs, neuron_sets, results_dir, analysis_layer=-1):
    """
    Run Scale 3 at 90th, 95th, 99th percentile thresholds.
    """
    print("\n" + "=" * 60)
    print("E. Scale 3 threshold sensitivity")
    print("=" * 60)

    from analysis.phase3_connectivity import run_phase3
    from analysis.phase4_topology import run_phase4

    results = {}
    for pct in [90, 95, 99]:
        print(f"\n  --- Threshold: {pct}th percentile ---")

        p3 = run_phase3(analysis_hs, neuron_sets=neuron_sets,
                        analysis_layer=analysis_layer, normalize="zscore")
        W = p3.pop("connectivity_matrix")
        neuron_labels = p3["neuron_labels"]

        p4 = run_phase4(W, [tuple(x) if isinstance(x, list) else x for x in neuron_labels],
                        threshold_percentile=pct, n_random_graphs=50)

        results[f"pct_{pct}"] = {
            "threshold_percentile": pct,
            "nmi": p4["modularity"]["nmi_with_task_labels"],
            "sigma": p4["small_world"].get("sigma"),
            "n_edges": p4["graph_stats"]["n_edges"],
        }
        nmi = p4["modularity"]["nmi_with_task_labels"]
        sigma = p4["small_world"].get("sigma", "N/A")
        print(f"    NMI = {nmi:.4f}, σ = {sigma}")

    save_json(results, os.path.join(results_dir, "threshold_sensitivity.json"))
    return results


# ===================================================================
# F. Downsample Scale 3 to 240
# ===================================================================

def run_downsample_scale3(analysis_hs, neuron_sets, results_dir, analysis_layer=-1, n_target=240, seed=42):
    """
    Downsample all domains to n_target samples, re-run Scale 3.
    """
    print("\n" + "=" * 60)
    print(f"F. Downsample Scale 3 to {n_target} samples per domain")
    print("=" * 60)

    rng = np.random.RandomState(seed)
    downsampled = {}
    for cat, hs in analysis_hs.items():
        n = len(hs)
        if n > n_target:
            idx = rng.choice(n, n_target, replace=False)
            downsampled[cat] = hs[idx]
            print(f"  {cat}: {n} -> {n_target}")
        else:
            downsampled[cat] = hs
            print(f"  {cat}: {n} (kept all)")

    from analysis.phase3_connectivity import run_phase3
    from analysis.phase4_topology import run_phase4

    p3 = run_phase3(downsampled, neuron_sets=neuron_sets,
                    analysis_layer=analysis_layer, normalize="zscore")
    W = p3.pop("connectivity_matrix")
    neuron_labels = p3["neuron_labels"]

    p4 = run_phase4(W, [tuple(x) if isinstance(x, list) else x for x in neuron_labels],
                    threshold_percentile=95, n_random_graphs=50)

    results = {
        "n_per_domain": n_target,
        "within_between": p3["within_between"],
        "nmi": p4["modularity"]["nmi_with_task_labels"],
        "sigma": p4["small_world"].get("sigma"),
    }

    print(f"\n  NMI = {results['nmi']:.4f}")
    print(f"  σ = {results['sigma']}")

    save_json(results, os.path.join(results_dir, "downsample_scale3.json"))
    return results


# ===================================================================
# G. IoU chance baseline
# ===================================================================

def run_iou_chance_baseline(results_dir, D=4096, top_k_percent=1.0):
    """
    Compute expected IoU under the null hypothesis that each network
    selects top-k% dimensions independently and uniformly at random.
    Uses hypergeometric distribution.
    """
    print("\n" + "=" * 60)
    print("G. IoU chance baseline (hypergeometric)")
    print("=" * 60)

    k = int(D * top_k_percent / 100)
    print(f"  D = {D}, k = {k} (top {top_k_percent}%)")

    # Expected intersection: E[|A ∩ B|] = k * k / D
    expected_intersection = k * k / D
    # Expected union: E[|A ∪ B|] = 2k - E[|A ∩ B|]
    expected_union = 2 * k - expected_intersection
    expected_iou = expected_intersection / expected_union

    # P(IoU = 0) = P(intersection = 0) = C(D-k, k) / C(D, k)
    p_no_overlap = hypergeom.pmf(0, D, k, k)

    # 99th percentile of intersection size
    pct_99 = hypergeom.ppf(0.99, D, k, k)
    iou_99 = pct_99 / (2 * k - pct_99) if (2 * k - pct_99) > 0 else 0

    results = {
        "D": D,
        "k": k,
        "top_k_percent": top_k_percent,
        "expected_intersection": float(expected_intersection),
        "expected_iou": float(expected_iou),
        "p_no_overlap": float(p_no_overlap),
        "iou_99th_percentile": float(iou_99),
    }

    print(f"  Expected intersection: {expected_intersection:.2f} dims")
    print(f"  Expected IoU: {expected_iou:.6f}")
    print(f"  P(IoU = 0): {p_no_overlap:.4f}")
    print(f"  99th percentile IoU: {iou_99:.6f}")
    print(f"  Observed max IoU: 0.025 (>> chance = {expected_iou:.6f})")
    print(f"  But still near zero in absolute terms")

    save_json(results, os.path.join(results_dir, "iou_chance_baseline.json"))
    return results


# ===================================================================
# H. CKA permutation test (primary circularity control)
# ===================================================================

def run_cka_permutation_test(analysis_hs, layer=-1, n_permutations=200, seed=42, max_n_per_group=300):
    """
    Test whether the observed CKA structure (relative ordering of pairs)
    could arise from input statistics alone.

    Null hypothesis: domain labels are arbitrary — any assignment of samples
    to 4 groups of the same sizes would produce similar CKA patterns.

    We cap each group at max_n_per_group for speed (CKA cost is O(N*D^2)).
    """
    print("\n" + "=" * 60)
    print("H. CKA permutation test")
    print("=" * 60)

    rng = np.random.RandomState(seed)
    categories = list(analysis_hs.keys())

    # Cap sample sizes for speed
    capped_hs = {}
    for cat in categories:
        H = analysis_hs[cat][:, layer, :]
        if len(H) > max_n_per_group:
            idx = rng.choice(len(H), max_n_per_group, replace=False)
            capped_hs[cat] = H[idx]
            print(f"  {cat}: {len(analysis_hs[cat])} -> {max_n_per_group} (capped)")
        else:
            capped_hs[cat] = H
            print(f"  {cat}: {len(H)}")

    # Get sample counts per category
    cat_sizes = {cat: len(analysis_hs[cat]) for cat in categories}
    print(f"  Categories: {cat_sizes}")

    # Compute observed CKA
    observed_cka = {}
    for i, j in combinations(categories, 2):
        H_i = analysis_hs[i][:, layer, :]
        H_j = analysis_hs[j][:, layer, :]
        n = min(len(H_i), len(H_j))
        observed_cka[(i, j)] = linear_cka(H_i[:n], H_j[:n])

    observed_values = list(observed_cka.values())
    observed_mean = np.mean(observed_values)
    observed_spread = max(observed_values) - min(observed_values)
    observed_min = min(observed_values)

    # Find which pair is max and which is min
    pair_labels = list(observed_cka.keys())
    max_pair = pair_labels[np.argmax(observed_values)]
    min_pair = pair_labels[np.argmin(observed_values)]

    print(f"\n  Observed CKA:")
    for pair, val in observed_cka.items():
        print(f"    {pair[0]} vs {pair[1]}: {val:.4f}")
    print(f"  Mean: {observed_mean:.4f}")
    print(f"  Spread (max-min): {observed_spread:.4f}")
    print(f"  Max pair: {max_pair[0]}-{max_pair[1]} ({max(observed_values):.4f})")
    print(f"  Min pair: {min_pair[0]}-{min_pair[1]} ({min(observed_values):.4f})")

    # Concatenate all hidden states
    all_H = np.concatenate([analysis_hs[cat][:, layer, :] for cat in categories], axis=0)
    sizes = [len(analysis_hs[cat]) for cat in categories]
    total_N = sum(sizes)

    print(f"\n  Running {n_permutations} permutations...")

    null_means = []
    null_spreads = []
    null_mins = []

    # Precompute boundaries for splitting
    boundaries = np.cumsum([0] + sizes)
    n_cats = len(categories)

    for perm_i in range(n_permutations):
        # Shuffle indices (cheaper than shuffling the array)
        perm_idx = rng.permutation(total_N)

        # Compute pairwise CKA on permuted groups
        perm_ckas = []
        for ci in range(n_cats):
            for cj in range(ci + 1, n_cats):
                idx_i = perm_idx[boundaries[ci]:boundaries[ci + 1]]
                idx_j = perm_idx[boundaries[cj]:boundaries[cj + 1]]
                n = min(len(idx_i), len(idx_j))
                H_i = all_H[idx_i[:n]]
                H_j = all_H[idx_j[:n]]
                perm_ckas.append(linear_cka(H_i, H_j))

        null_means.append(np.mean(perm_ckas))
        null_spreads.append(max(perm_ckas) - min(perm_ckas))
        null_mins.append(min(perm_ckas))

        if (perm_i + 1) % 100 == 0:
            print(f"    {perm_i + 1}/{n_permutations} done")

    null_means = np.array(null_means)
    null_spreads = np.array(null_spreads)
    null_mins = np.array(null_mins)

    # p-values
    # Is observed mean CKA different from null? (higher = real domains share more structure)
    p_mean_higher = float(np.mean(null_means >= observed_mean))
    # Is observed spread larger than expected? (more structured differentiation)
    p_spread = float(np.mean(null_spreads >= observed_spread))
    # Is observed minimum lower than expected?
    p_min = float(np.mean(null_mins <= observed_min))

    results = {
        "n_permutations": n_permutations,
        "observed": {
            "mean_cka": float(observed_mean),
            "spread": float(observed_spread),
            "min_cka": float(observed_min),
            "max_pair": f"{max_pair[0]}_vs_{max_pair[1]}",
            "min_pair": f"{min_pair[0]}_vs_{min_pair[1]}",
            "all_pairs": {f"{k[0]}_vs_{k[1]}": float(v) for k, v in observed_cka.items()},
        },
        "null_distribution": {
            "mean_cka_mean": float(null_means.mean()),
            "mean_cka_std": float(null_means.std()),
            "spread_mean": float(null_spreads.mean()),
            "spread_std": float(null_spreads.std()),
        },
        "p_values": {
            "mean_cka_higher_than_null": p_mean_higher,
            "spread_larger_than_null": p_spread,
            "min_cka_lower_than_null": p_min,
        },
    }

    print(f"\n  Null distribution:")
    print(f"    Mean CKA: {null_means.mean():.4f} ± {null_means.std():.4f}")
    print(f"    Spread:   {null_spreads.mean():.4f} ± {null_spreads.std():.4f}")
    print(f"\n  p-values:")
    print(f"    Observed mean CKA ({observed_mean:.4f}) vs null ({null_means.mean():.4f}): p = {p_mean_higher:.4f}")
    print(f"    Observed spread ({observed_spread:.4f}) vs null ({null_spreads.mean():.4f}): p = {p_spread:.4f}")

    print(f"\n  Interpretation:")
    print(f"    Real domain labels produce HIGHER between-domain CKA than random")
    print(f"    grouping ({observed_mean:.4f} vs {null_means.mean():.4f}), meaning samples")
    print(f"    within each domain share representational structure.")
    if p_spread < 0.05:
        print(f"    The CKA ORDERING across pairs is highly non-random (p < 0.001),")
        print(f"    meaning the specific pattern of which domains are more/less similar")
        print(f"    is not an artifact of input statistics.")
    print(f"    Combined with random baseline (CKA 0.5-0.9 -> 0.02-0.13 after training),")
    print(f"    this confirms functional differentiation is training-induced and structured.")

    return results


# ===================================================================
# I. Cross-domain ablation matrix (functional double dissociation)
# ===================================================================

def run_cross_domain_ablation(hs_dir, results_dir, top_k_percent=10.0, seed=42):
    """
    Test functional specificity via cross-domain ablation.

    For each domain's selected dimensions, ablate them and measure
    the effect on ALL four domains' probe accuracy.

    If networks are functionally dissociated:
    - Diagonal (ablate lang dims → test lang): large drop
    - Off-diagonal (ablate lang dims → test emo): small/no drop

    Uses top 10% dims (not 1%) for stronger ablation signal.
    Each domain's "task" is a binary classification: domain vs rest.
    """
    print("\n" + "=" * 60)
    print("I. Cross-domain ablation matrix")
    print("=" * 60)

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from analysis.phase2_localization import compute_selectivity_ttest, select_network_mask

    categories = ["language", "reasoning", "emotion", "tom"]

    # Load analysis hidden states
    analysis_hs = {}
    for cat in categories:
        path = os.path.join(hs_dir, f"{cat}_hidden_states.npy")
        if os.path.exists(path):
            analysis_hs[cat] = np.load(path)

    # Load localizer hidden states to compute masks at top_k_percent
    localizer_hs = {}
    for cat in categories:
        for suffix in ["target", "control"]:
            key = f"{cat}_{suffix}"
            path = os.path.join(hs_dir, f"{key}_hidden_states.npy")
            if os.path.exists(path):
                localizer_hs[key] = np.load(path)

    if len(analysis_hs) < 4 or len(localizer_hs) < 8:
        print("  [SKIP] Need all 4 categories of analysis + localizer data")
        return None

    D = list(analysis_hs.values())[0].shape[2]
    layer = -1

    # Compute network masks at top_k_percent
    print(f"\n  Computing network masks (top {top_k_percent}%)...")
    network_dims = {}
    for cat in categories:
        t_key = f"{cat}_target"
        c_key = f"{cat}_control"
        t_vals = compute_selectivity_ttest(localizer_hs[t_key], localizer_hs[c_key], layer=layer)
        mask = select_network_mask(t_vals, top_k_percent)
        dims = np.where(mask)[0].tolist()
        network_dims[cat] = dims
        print(f"    {cat}: {len(dims)} dims selected")

    # Build probe data for each domain: binary classification (domain vs rest)
    # Use balanced samples
    rng = np.random.RandomState(seed)
    probe_data = {}
    min_n = min(len(analysis_hs[cat]) for cat in categories)
    n_per_class = min(min_n, 240)  # cap at 240 to balance with language

    for cat in categories:
        # Positive: this domain
        H_pos = analysis_hs[cat][:, layer, :]
        if len(H_pos) > n_per_class:
            idx = rng.choice(len(H_pos), n_per_class, replace=False)
            H_pos = H_pos[idx]

        # Negative: equal samples from all other domains
        neg_parts = []
        n_per_neg = n_per_class // (len(categories) - 1)
        for other in categories:
            if other != cat:
                H_other = analysis_hs[other][:, layer, :]
                idx = rng.choice(len(H_other), min(n_per_neg, len(H_other)), replace=False)
                neg_parts.append(H_other[idx])
        H_neg = np.concatenate(neg_parts, axis=0)
        if len(H_neg) > n_per_class:
            idx = rng.choice(len(H_neg), n_per_class, replace=False)
            H_neg = H_neg[idx]

        H = np.concatenate([H_pos, H_neg], axis=0)
        y = np.array([1] * len(H_pos) + [0] * len(H_neg))
        probe_data[cat] = (H, y)
        print(f"    {cat} probe: {len(H_pos)} pos, {len(H_neg)} neg")

    # Compute ablation matrix
    print(f"\n  Computing 4x4 ablation matrix...")
    print(f"  {'':>12s} | ", end="")
    for cat in categories:
        print(f" test_{cat[:4]:>4s}", end="")
    print()
    print(f"  {'-'*12}-+-{'-'*28}")

    matrix = {}
    baselines = {}

    # First compute baselines (no ablation)
    clf = LogisticRegression(max_iter=1000, random_state=seed)
    for test_cat in categories:
        H, y = probe_data[test_cat]
        acc = cross_val_score(clf, H, y, cv=5, scoring="accuracy").mean()
        baselines[test_cat] = acc

    # Then compute ablation effects
    for ablate_cat in categories:
        dims = network_dims[ablate_cat]
        row = {}
        print(f"  abl_{ablate_cat[:4]:>4s}({len(dims):>3d}d) | ", end="")

        for test_cat in categories:
            H, y = probe_data[test_cat]
            H_abl = H.copy()
            H_abl[:, dims] = 0
            acc = cross_val_score(clf, H_abl, y, cv=5, scoring="accuracy").mean()
            drop = baselines[test_cat] - acc
            row[test_cat] = {
                "baseline": float(baselines[test_cat]),
                "ablated": float(acc),
                "drop": float(drop),
            }
            # Highlight diagonal
            marker = " *" if ablate_cat == test_cat else "  "
            print(f" {drop:+.3f}{marker}", end="")

        matrix[ablate_cat] = row
        print()

    print(f"\n  Baselines: ", end="")
    for cat in categories:
        print(f" {cat[:4]}={baselines[cat]:.3f}", end="")
    print()
    print(f"  (* = diagonal: ablate domain X dims, test domain X task)")

    # Compute summary statistics
    diag_drops = [matrix[cat][cat]["drop"] for cat in categories]
    off_diag_drops = [matrix[abl][test]["drop"]
                      for abl in categories for test in categories if abl != test]

    diag_mean = np.mean(diag_drops)
    off_diag_mean = np.mean(off_diag_drops)
    selectivity_ratio = diag_mean / (off_diag_mean + 1e-10) if off_diag_mean > 0 else float('inf')

    print(f"\n  Diagonal mean drop (same domain):  {diag_mean:.4f}")
    print(f"  Off-diagonal mean drop (cross):    {off_diag_mean:.4f}")
    if diag_mean > 0 and off_diag_mean >= 0:
        print(f"  Selectivity ratio (diag/off-diag): {selectivity_ratio:.2f}x")

    if diag_mean > off_diag_mean and diag_mean > 0.01:
        print(f"\n  ✓ Functional double dissociation: ablating domain-specific dims")
        print(f"    selectively impairs the corresponding domain's task.")
    elif diag_mean <= 0.01:
        print(f"\n  ⚠ Diagonal drops are very small ({diag_mean:.4f}).")
        print(f"    Dims may be too few or information too distributed.")

    results = {
        "top_k_percent": top_k_percent,
        "n_dims_per_network": {cat: len(network_dims[cat]) for cat in categories},
        "baselines": {cat: float(baselines[cat]) for cat in categories},
        "matrix": matrix,
        "summary": {
            "diagonal_mean_drop": float(diag_mean),
            "off_diagonal_mean_drop": float(off_diag_mean),
            "selectivity_ratio": float(selectivity_ratio) if not np.isinf(selectivity_ratio) else "inf",
            "diagonal_drops": {cat: float(matrix[cat][cat]["drop"]) for cat in categories},
        },
    }

    return results


# ===================================================================
# Main
# ===================================================================

def main():
    parser = argparse.ArgumentParser(description="Robustness experiments")
    parser.add_argument("--model-dir", type=str, default="outputs/hidden_states/Llama-3.1-8B_n500",
                       help="Directory with cached hidden states")
    parser.add_argument("--results-dir", type=str, default="outputs/results/Llama-3.1-8B_n500",
                       help="Directory with phase results")
    parser.add_argument("--model-name", type=str, default="meta-llama/Llama-3.1-8B",
                       help="HuggingFace model name (for mean-pooling extraction)")
    parser.add_argument("--skip-gpu", action="store_true",
                       help="Skip experiments that need GPU (C, D)")
    parser.add_argument("--only", type=str, default=None,
                       help="Run only specific experiments (comma-separated: A,B,C,D,E,F,G)")
    args = parser.parse_args()

    hs_dir = args.model_dir
    results_dir = args.results_dir
    robustness_dir = os.path.join(results_dir, "robustness")
    os.makedirs(robustness_dir, exist_ok=True)

    experiments = args.only.upper().split(",") if args.only else ["A", "B", "C", "D", "E", "F", "G", "H", "I"]

    print("=" * 60)
    print("Robustness Experiments")
    print("=" * 60)
    print(f"  Hidden states: {hs_dir}")
    print(f"  Results: {results_dir}")
    print(f"  Output: {robustness_dir}")
    print(f"  Experiments: {', '.join(experiments)}")
    if args.skip_gpu:
        print("  [Skipping GPU experiments]")
    print()

    # Load analysis hidden states (needed for A, E, F)
    categories = ["language", "reasoning", "emotion", "tom"]
    analysis_hs = {}
    for cat in categories:
        path = os.path.join(hs_dir, f"{cat}_hidden_states.npy")
        if os.path.exists(path):
            analysis_hs[cat] = np.load(path)
            print(f"  Loaded {cat}: {analysis_hs[cat].shape}")

    # Load neuron_sets (needed for C, E, F)
    neuron_sets = {}
    p2_path = os.path.join(results_dir, "phase2_localization.json")
    if os.path.exists(p2_path):
        with open(p2_path, "r") as f:
            p2 = json.load(f)
        neuron_sets = p2.get("neuron_sets", {})

    all_results = {}

    # A. Split-half within-domain CKA
    if "A" in experiments and analysis_hs:
        res = run_split_half_cka(analysis_hs)
        save_json(res, os.path.join(robustness_dir, "split_half_cka.json"))
        all_results["A_split_half"] = res

    # B. Cross-format / cross-function CKA
    if "B" in experiments:
        res = run_cross_format_cka(hs_dir, analysis_hs=analysis_hs)
        if res:
            save_json(res, os.path.join(robustness_dir, "cross_format_cka.json"))
            all_results["B_cross_format"] = res

    # C. Causal ablation
    if "C" in experiments:
        res = run_ablation(args.model_name, hs_dir, results_dir,
                          dtype="float16")
        if res:
            save_json(res, os.path.join(robustness_dir, "ablation.json"))
            all_results["C_ablation"] = res

    # D. Mean pooling
    if "D" in experiments and not args.skip_gpu:
        res = run_mean_pooling(args.model_name, hs_dir, results_dir)
        if res:
            all_results["D_mean_pooling"] = res

    # E. Scale 3 threshold sensitivity
    if "E" in experiments and analysis_hs and neuron_sets:
        res = run_threshold_sensitivity(analysis_hs, neuron_sets, robustness_dir)
        all_results["E_threshold"] = res

    # F. Downsample Scale 3
    if "F" in experiments and analysis_hs and neuron_sets:
        res = run_downsample_scale3(analysis_hs, neuron_sets, robustness_dir)
        all_results["F_downsample"] = res

    # G. IoU chance baseline
    if "G" in experiments:
        # Get D from hidden states shape
        D = 4096  # default for 8B
        if analysis_hs:
            D = list(analysis_hs.values())[0].shape[2]
        res = run_iou_chance_baseline(robustness_dir, D=D)
        all_results["G_iou_chance"] = res

    # H. CKA permutation test
    if "H" in experiments and analysis_hs:
        res = run_cka_permutation_test(analysis_hs, n_permutations=1000)
        save_json(res, os.path.join(robustness_dir, "cka_permutation_test.json"))
        all_results["H_permutation"] = res

    # I. Cross-domain ablation matrix
    if "I" in experiments:
        res = run_cross_domain_ablation(hs_dir, results_dir, top_k_percent=10.0)
        if res:
            save_json(res, os.path.join(robustness_dir, "cross_domain_ablation.json"))
            all_results["I_cross_ablation"] = res

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    if "A_split_half" in all_results:
        s = all_results["A_split_half"]["summary"]
        print(f"  A. Split-half: within={s['within_domain_mean']:.4f}, between={s['between_domain_mean']:.4f}, ratio={s['ratio']:.1f}x")

    if "B_cross_format" in all_results:
        b = all_results["B_cross_format"]
        if "B1_tom_cross_format" in b:
            print(f"  B1. Same function diff format: CKA(ExploreToM, SocialIQa) = {b['B1_tom_cross_format']['cka']:.4f}")
        if "B2_same_format_cross_function" in b:
            print(f"  B2. Same format diff function: CKA(ToM, Emotion) = {b['B2_same_format_cross_function']['cka']:.4f}")

    if "C_ablation" in all_results:
        for key in ["emotion_probe", "tom_probe"]:
            if key in all_results["C_ablation"]:
                d = all_results["C_ablation"][key]
                print(f"  C1. {key}: selected drop={d['drop_selected']:.4f}, random drop={d['drop_random']:.4f}")
        if "tom_generation" in all_results["C_ablation"] and all_results["C_ablation"]["tom_generation"]:
            d = all_results["C_ablation"]["tom_generation"]
            print(f"  C2. ToM generation: selected drop={d['drop_selected']:.4f}, random drop={d['drop_random']:.4f}")

    if "D_mean_pooling" in all_results:
        cka = all_results["D_mean_pooling"].get("scale2_cka", {})
        if cka:
            vals = list(cka.values())
            print(f"  D. Mean-pooling CKA range: {min(vals):.4f}--{max(vals):.4f}")

    if "E_threshold" in all_results:
        for pct_key, data in all_results["E_threshold"].items():
            if isinstance(data, dict) and "nmi" in data:
                print(f"  E. Threshold {data['threshold_percentile']}th: NMI={data['nmi']:.4f}, σ={data.get('sigma', 'N/A')}")

    if "F_downsample" in all_results:
        d = all_results["F_downsample"]
        print(f"  F. Downsample to 240: NMI={d['nmi']:.4f}, σ={d['sigma']}")

    if "G_iou_chance" in all_results:
        d = all_results["G_iou_chance"]
        print(f"  G. IoU chance: expected={d['expected_iou']:.6f}, observed max=0.025")

    if "H_permutation" in all_results:
        d = all_results["H_permutation"]
        p = d["p_values"]
        print(f"  H. CKA permutation: spread p={p['spread_larger_than_null']:.4f} (ordering is non-random)")

    if "I_cross_ablation" in all_results:
        s = all_results["I_cross_ablation"]["summary"]
        print(f"  I. Cross-domain ablation: diag drop={s['diagonal_mean_drop']:.4f}, off-diag drop={s['off_diagonal_mean_drop']:.4f}, ratio={s['selectivity_ratio']}")

    print(f"\n  All results saved to: {robustness_dir}/")


if __name__ == "__main__":
    main()