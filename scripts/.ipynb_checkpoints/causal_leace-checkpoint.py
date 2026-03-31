#!/usr/bin/env python3
"""
Causal Validation via Concept Erasure (LEACE-style)

For each domain, compute the target-vs-control direction from localizer
hidden states, then project out that direction at inference time.
If domain representations are truly dissociated, erasing domain X's
direction should selectively impair domain X performance while
preserving other domains.

Two modes:
  1. All-layer erasure: project out direction at every layer simultaneously
  2. Per-layer sweep: project out at one layer at a time (32 experiments)

Both use the same rank-1 orthogonal projection: h' = h - (h·d)d
where d is the unit-norm mean-difference direction between target and
control localizer activations at that layer.

Usage:
    PYTHONPATH=/root/brain-like-eval \
    python scripts/causal_leace.py \
        --model-name "meta-llama/Llama-3.1-8B" \
        --hs-dir "outputs/hidden_states/Llama-3.1-8B_n500" \
        --results-dir "outputs/results/Llama-3.1-8B_n500" \
        --config configs/models/llama31_8b.yaml \
        --max-eval-samples 500
"""

import os, gc, json, argparse, time, glob, csv
import numpy as np
from typing import Dict, List, Tuple
import torch

DOMAINS = ["language", "reasoning", "emotion", "tom"]


# =====================================================================
# 1. Compute erasure directions from localizer hidden states
# =====================================================================

def compute_erasure_directions(hs_dir: str) -> Dict[str, Dict[int, np.ndarray]]:
    """
    For each domain and each layer, compute the unit-norm mean-difference
    direction between target and control localizer activations.

    Returns: {domain: {layer: direction_vector (D,)}}
    """
    directions = {}

    for cat in DOMAINS:
        t_path = os.path.join(hs_dir, f"{cat}_target_hidden_states.npy")
        c_path = os.path.join(hs_dir, f"{cat}_control_hidden_states.npy")

        if not os.path.exists(t_path) or not os.path.exists(c_path):
            print(f"  [SKIP] {cat}: hidden states not found")
            continue

        T = np.load(t_path)  # (N_t, n_layers, D)
        C = np.load(c_path)  # (N_c, n_layers, D)
        n_layers = T.shape[1]

        print(f"  {cat}: target={T.shape}, control={C.shape}")

        cat_dirs = {}
        for layer in range(n_layers):
            t_mean = T[:, layer, :].mean(axis=0)  # (D,)
            c_mean = C[:, layer, :].mean(axis=0)  # (D,)
            d = t_mean - c_mean
            norm = np.linalg.norm(d)
            if norm < 1e-10:
                d = np.zeros_like(d)
            else:
                d = d / norm
            cat_dirs[layer] = d

        directions[cat] = cat_dirs

    return directions


def compute_leace_directions(hs_dir: str) -> Dict[str, Dict[int, np.ndarray]]:
    """
    Full LEACE: whiten by pooled within-class covariance, then find the
    direction that maximally separates classes in whitened space.
    Falls back to mean-diff if covariance is singular.

    Returns: {domain: {layer: direction_vector (D,)}}
    """
    directions = {}

    for cat in DOMAINS:
        t_path = os.path.join(hs_dir, f"{cat}_target_hidden_states.npy")
        c_path = os.path.join(hs_dir, f"{cat}_control_hidden_states.npy")

        if not os.path.exists(t_path) or not os.path.exists(c_path):
            print(f"  [SKIP] {cat}: hidden states not found")
            continue

        T = np.load(t_path)
        C = np.load(c_path)
        n_layers = T.shape[1]
        D = T.shape[2]

        print(f"  {cat}: target={T.shape}, control={C.shape}")

        cat_dirs = {}
        for layer in range(n_layers):
            Tl = T[:, layer, :]  # (N_t, D)
            Cl = C[:, layer, :]  # (N_c, D)

            t_mean = Tl.mean(axis=0)
            c_mean = Cl.mean(axis=0)
            d_raw = t_mean - c_mean

            # Try whitened direction (Fisher's LDA direction)
            try:
                Tl_c = Tl - t_mean
                Cl_c = Cl - c_mean
                # Pooled within-class covariance (use shrinkage for stability)
                n_t, n_c = Tl.shape[0], Cl.shape[0]
                S_w = (Tl_c.T @ Tl_c + Cl_c.T @ Cl_c) / (n_t + n_c - 2)
                # Shrinkage: S_w = (1-alpha)*S_w + alpha*trace(S_w)/D * I
                alpha = 0.1
                S_w = (1 - alpha) * S_w + alpha * np.trace(S_w) / D * np.eye(D)
                # LDA direction: S_w^{-1} @ (mu_t - mu_c)
                d = np.linalg.solve(S_w, d_raw)
            except np.linalg.LinAlgError:
                d = d_raw

            norm = np.linalg.norm(d)
            if norm < 1e-10:
                d = np.zeros_like(d)
            else:
                d = d / norm
            cat_dirs[layer] = d

        directions[cat] = cat_dirs

    return directions


# =====================================================================
# 2. Erasure hooks
# =====================================================================

class ConceptErasureHook:
    """Hook that projects out a direction from hidden states."""

    def __init__(self, model):
        self.model = model
        self.handles = []

    def attach_all_layers(self, directions: Dict[int, np.ndarray]):
        """Apply erasure at every layer."""
        self.detach()
        for layer_idx, d in directions.items():
            if np.linalg.norm(d) < 1e-10:
                continue
            d_tensor = torch.tensor(d, dtype=torch.float32)
            layer_module = self.model.model.layers[layer_idx]

            def make_hook(direction):
                def hook_fn(module, inp, output):
                    hs = output[0] if isinstance(output, tuple) else output
                    device = hs.device
                    dtype = hs.dtype
                    d = direction.to(device)
                    # Project out: h' = h - (h·d)d
                    proj = (hs.float() @ d).unsqueeze(-1) * d  # (B, S, D)
                    hs_new = hs.float() - proj
                    if isinstance(output, tuple):
                        return (hs_new.to(dtype),) + output[1:]
                    return hs_new.to(dtype)
                return hook_fn

            h = layer_module.register_forward_hook(make_hook(d_tensor))
            self.handles.append(h)

    def attach_single_layer(self, layer_idx: int, direction: np.ndarray):
        """Apply erasure at a single layer only."""
        self.detach()
        if np.linalg.norm(direction) < 1e-10:
            return
        d_tensor = torch.tensor(direction, dtype=torch.float32)
        layer_module = self.model.model.layers[layer_idx]

        def make_hook(d):
            def hook_fn(module, inp, output):
                hs = output[0] if isinstance(output, tuple) else output
                device = hs.device
                dtype = hs.dtype
                dv = d.to(device)
                proj = (hs.float() @ dv).unsqueeze(-1) * dv
                hs_new = hs.float() - proj
                if isinstance(output, tuple):
                    return (hs_new.to(dtype),) + output[1:]
                return hs_new.to(dtype)
            return hook_fn

        h = layer_module.register_forward_hook(make_hook(d_tensor))
        self.handles.append(h)

    def attach_layer_window(self, directions: Dict[int, np.ndarray],
                           center: int, window: int = 2):
        """Apply erasure at a window of layers around center."""
        self.detach()
        for layer_idx in range(max(0, center - window),
                              min(len(directions), center + window + 1)):
            if layer_idx in directions:
                d = directions[layer_idx]
                if np.linalg.norm(d) < 1e-10:
                    continue
                d_tensor = torch.tensor(d, dtype=torch.float32)
                layer_module = self.model.model.layers[layer_idx]

                def make_hook(dv):
                    def hook_fn(module, inp, output):
                        hs = output[0] if isinstance(output, tuple) else output
                        device = hs.device
                        dtype = hs.dtype
                        d = dv.to(device)
                        proj = (hs.float() @ d).unsqueeze(-1) * d
                        hs_new = hs.float() - proj
                        if isinstance(output, tuple):
                            return (hs_new.to(dtype),) + output[1:]
                        return hs_new.to(dtype)
                    return hook_fn

                h = layer_module.register_forward_hook(make_hook(d_tensor))
                self.handles.append(h)

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []


# =====================================================================
# 3. Task-specific evaluation (reused)
# =====================================================================

def eval_language_blimp(model, tokenizer, items, max_length=512):
    correct = 0
    device = next(model.parameters()).device
    for item in items:
        losses = []
        for text in [item["good"], item["bad"]]:
            inputs = tokenizer(text, return_tensors="pt", truncation=True,
                             max_length=max_length).to(device)
            with torch.no_grad():
                out = model(**inputs, labels=inputs["input_ids"])
                losses.append(out.loss.item())
        if losses[0] < losses[1]:
            correct += 1
    return correct / len(items) if items else 0.0


def eval_reasoning_arc(model, tokenizer, items, max_length=512):
    correct = 0
    device = next(model.parameters()).device
    for item in items:
        inputs = tokenizer(item["prompt"], return_tensors="pt", truncation=True,
                         max_length=max_length).to(device)
        with torch.no_grad():
            logits = model(**inputs).logits[0, -1, :]
        choice_logits = []
        for letter in item["choice_letters"]:
            tids = tokenizer.encode(f" {letter}", add_special_tokens=False)
            choice_logits.append(logits[tids[0]].item() if tids else float("-inf"))
        if np.argmax(choice_logits) == item["correct_idx"]:
            correct += 1
    return correct / len(items) if items else 0.0


def eval_emotion_classification(model, tokenizer, items, max_length=512):
    correct = 0
    device = next(model.parameters()).device
    for item in items:
        inputs = tokenizer(item["prompt"], return_tensors="pt", truncation=True,
                         max_length=max_length).to(device)
        with torch.no_grad():
            logits = model(**inputs).logits[0, -1, :]
        label_logits = []
        for label_tok in item["label_tokens"]:
            tids = tokenizer.encode(f" {label_tok}", add_special_tokens=False)
            label_logits.append(logits[tids[0]].item() if tids else float("-inf"))
        if np.argmax(label_logits) == item["correct_idx"]:
            correct += 1
    return correct / len(items) if items else 0.0


def eval_tom_accuracy(model, tokenizer, items, max_length=512):
    correct = 0
    total = 0
    device = next(model.parameters()).device
    for item in items:
        inputs = tokenizer(item["prompt"], return_tensors="pt", truncation=True,
                         max_length=max_length).to(device)
        with torch.no_grad():
            logits = model(**inputs).logits[0, -1, :]
        correct_ids = tokenizer.encode(item["correct_first_token"],
                                       add_special_tokens=False)
        if not correct_ids:
            continue
        top5 = torch.topk(logits, 5).indices.tolist()
        if correct_ids[0] in top5:
            correct += 1
        total += 1
    return correct / total if total > 0 else 0.0


EVAL_FNS = {
    "language": eval_language_blimp,
    "reasoning": eval_reasoning_arc,
    "emotion": eval_emotion_classification,
    "tom": eval_tom_accuracy,
}


def evaluate_all_domains(model, tokenizer, eval_data):
    return {d: EVAL_FNS[d](model, tokenizer, eval_data.get(d, []))
            for d in DOMAINS if d in eval_data and eval_data[d]}


# =====================================================================
# 4. Eval data loaders (reused)
# =====================================================================

def load_all_eval_data(config, max_per_domain=500, seed=42):
    from datasets import load_dataset
    import random
    random.seed(seed)
    eval_data = {}

    print("  Loading Language eval (BLiMP)...")
    try:
        items = []
        for phenom in ["adjunct_island", "anaphor_gender_agreement",
                       "determiner_noun_agreement_1",
                       "existential_there_quantifier_raising",
                       "sentential_negation_npi_scope",
                       "wh_questions_subject_gap",
                       "irregular_past_participle_adjectives",
                       "animate_subject_trans", "causative",
                       "drop_argument"]:
            try:
                ds = load_dataset("nyu-mll/blimp", phenom, split="train")
                for ex in ds:
                    items.append({"good": ex["sentence_good"],
                                  "bad": ex["sentence_bad"]})
            except Exception:
                pass
        random.shuffle(items)
        eval_data["language"] = items[:max_per_domain]
        print(f"    {len(eval_data['language'])} BLiMP pairs")
    except Exception as e:
        print(f"    [SKIP] {e}")

    print("  Loading Reasoning eval (ARC-Challenge)...")
    try:
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        items = []
        for ex in ds:
            choices = ex["choices"]
            labels, texts = choices["label"], choices["text"]
            if len(labels) < 2:
                continue
            choice_str = "  ".join(f"{l}) {t}" for l, t in zip(labels, texts))
            prompt = (f"Answer the following question.\n"
                     f"Question: {ex['question']}\n{choice_str}\n"
                     f"Your answer is:")
            correct_idx = (labels.index(ex["answerKey"])
                          if ex["answerKey"] in labels else 0)
            items.append({"prompt": prompt, "choice_letters": labels,
                         "correct_idx": correct_idx})
        random.shuffle(items)
        eval_data["reasoning"] = items[:max_per_domain]
        print(f"    {len(eval_data['reasoning'])} ARC items")
    except Exception as e:
        print(f"    [SKIP] {e}")
        eval_data["reasoning"] = []

    print("  Loading Emotion eval (GoEmotions)...")
    EMOTION_LABELS = [
        "admiration", "amusement", "anger", "annoyance", "approval", "caring",
        "confusion", "curiosity", "desire", "disappointment", "disapproval",
        "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
        "joy", "love", "nervousness", "optimism", "pride", "realization",
        "relief", "remorse", "sadness", "surprise"
    ]
    try:
        ds = load_dataset("google-research-datasets/go_emotions",
                         "simplified", split="test")
        items = []
        for ex in ds:
            label_ids = ex["labels"]
            if (len(label_ids) != 1 or label_ids[0] >= len(EMOTION_LABELS)
                    or label_ids[0] == 27):
                continue
            prompt = (f'Text: "{ex["text"]}"\n'
                     f'The emotion expressed in this text is:')
            items.append({"prompt": prompt, "label_tokens": EMOTION_LABELS,
                         "correct_idx": label_ids[0]})
        random.shuffle(items)
        eval_data["emotion"] = items[:max_per_domain]
        print(f"    {len(eval_data['emotion'])} GoEmotions items")
    except Exception as e:
        print(f"    [SKIP] {e}")
        eval_data["emotion"] = []

    print("  Loading ToM eval (ExploreToM)...")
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
            first_token = f" {answer.strip().split()[0]}"
            items.append({"prompt": prompt,
                         "correct_first_token": first_token})
        random.shuffle(items)
        eval_data["tom"] = items[:max_per_domain]
        print(f"    {len(eval_data['tom'])} ExploreToM items")
    except Exception as e:
        print(f"    [SKIP] {e}")
        eval_data["tom"] = []

    return eval_data


# =====================================================================
# 5. Main experiments
# =====================================================================

def run_all_layer_erasure(model, tokenizer, directions, eval_data, baseline):
    """
    Experiment 1: Erase each domain's direction at ALL layers simultaneously.
    Produces a 4×4 matrix of (erase_domain × eval_domain) accuracy.
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT 1: All-Layer Concept Erasure (4×4 matrix)")
    print("=" * 70)

    results = {"baseline": baseline}

    for erase_domain in DOMAINS:
        if erase_domain not in directions:
            continue

        print(f"\n  Erasing: {erase_domain}")
        hook = ConceptErasureHook(model)
        hook.attach_all_layers(directions[erase_domain])
        erased_acc = evaluate_all_domains(model, tokenizer, eval_data)
        hook.detach()

        drops = {}
        for ed in DOMAINS:
            if ed in erased_acc:
                drop = erased_acc[ed] - baseline[ed]
                drops[ed] = drop
                marker = " <--" if ed == erase_domain else ""
                print(f"    {ed}: {baseline[ed]:.4f} → {erased_acc[ed]:.4f} "
                      f"(Δ={drop:+.4f}){marker}")

        results[erase_domain] = {"erased": erased_acc, "drops": drops}

    # Print 4×4 matrix
    print(f"\n  4×4 Concept Erasure Matrix (accuracy drop):")
    print(f"  {'erase↓ eval→':>14s} |" +
          "".join(f" {d[:8]:>8s}" for d in DOMAINS))
    print(f"  {'-'*14}-+-{'-'*40}")
    for ed in DOMAINS:
        if ed not in results or ed == "baseline":
            continue
        row = f"  {ed:>14s} |"
        for td in DOMAINS:
            drop = results[ed]["drops"].get(td, 0)
            row += f" {drop:+8.4f}"
        print(row)

    return results


def run_per_layer_sweep(model, tokenizer, directions, eval_data, baseline):
    """
    Experiment 2: Erase each domain's direction one layer at a time.
    Shows which layers carry the most domain-specific information.
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT 2: Per-Layer Erasure Sweep")
    print("=" * 70)

    results = {"baseline": baseline}

    for erase_domain in DOMAINS:
        if erase_domain not in directions:
            continue

        n_layers = len(directions[erase_domain])
        print(f"\n  Erasing {erase_domain} per layer ({n_layers} layers)...")

        layer_results = {}
        for layer in range(n_layers):
            hook = ConceptErasureHook(model)
            hook.attach_single_layer(layer, directions[erase_domain][layer])
            erased_acc = evaluate_all_domains(model, tokenizer, eval_data)
            hook.detach()

            layer_results[layer] = erased_acc

            # Print every 8 layers + last
            if layer % 8 == 0 or layer == n_layers - 1:
                on_domain = erased_acc.get(erase_domain, 0)
                drop = on_domain - baseline.get(erase_domain, 0)
                print(f"    layer {layer:2d}: {erase_domain} "
                      f"{baseline.get(erase_domain, 0):.4f} → "
                      f"{on_domain:.4f} (Δ={drop:+.4f})")

        # Find peak layer (largest drop on target domain)
        peak_layer = min(layer_results.keys(),
                        key=lambda l: layer_results[l].get(erase_domain, 1))
        peak_drop = (layer_results[peak_layer].get(erase_domain, 0)
                    - baseline.get(erase_domain, 0))
        print(f"    Peak: layer {peak_layer} (Δ={peak_drop:+.4f})")

        # At peak layer, show all domains
        print(f"    At peak layer {peak_layer}:")
        for td in DOMAINS:
            if td in layer_results[peak_layer]:
                drop = layer_results[peak_layer][td] - baseline.get(td, 0)
                marker = " <--" if td == erase_domain else ""
                print(f"      {td}: {baseline.get(td, 0):.4f} → "
                      f"{layer_results[peak_layer][td]:.4f} "
                      f"(Δ={drop:+.4f}){marker}")

        results[erase_domain] = {
            "per_layer": {int(l): v for l, v in layer_results.items()},
            "peak_layer": int(peak_layer),
            "peak_drop": float(peak_drop),
        }

    return results


def run_window_sweep(model, tokenizer, directions, eval_data, baseline,
                     window=2):
    """
    Experiment 3: Erase with a sliding window of layers (window=2 means
    5 layers: center ± 2). More robust than single-layer.
    """
    print("\n" + "=" * 70)
    print(f"EXPERIMENT 3: Sliding Window Erasure (window={window})")
    print("=" * 70)

    results = {"baseline": baseline}

    for erase_domain in DOMAINS:
        if erase_domain not in directions:
            continue

        n_layers = len(directions[erase_domain])
        print(f"\n  Erasing {erase_domain} with window={window}...")

        window_results = {}
        for center in range(n_layers):
            hook = ConceptErasureHook(model)
            hook.attach_layer_window(directions[erase_domain],
                                    center, window)
            erased_acc = evaluate_all_domains(model, tokenizer, eval_data)
            hook.detach()
            window_results[center] = erased_acc

        # Find peak
        peak = min(window_results.keys(),
                  key=lambda l: window_results[l].get(erase_domain, 1))
        peak_drop = (window_results[peak].get(erase_domain, 0)
                    - baseline.get(erase_domain, 0))
        print(f"    Peak: center={peak} (Δ={peak_drop:+.4f})")

        # Print peak results
        for td in DOMAINS:
            if td in window_results[peak]:
                drop = window_results[peak][td] - baseline.get(td, 0)
                marker = " <--" if td == erase_domain else ""
                print(f"      {td}: Δ={drop:+.4f}{marker}")

        results[erase_domain] = {
            "per_center": {int(c): v for c, v in window_results.items()},
            "peak_center": int(peak),
            "peak_drop": float(peak_drop),
        }

    return results


# =====================================================================
# 6. Utilities
# =====================================================================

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
    with open(path, "w") as f:
        json.dump(deep(results), f, indent=2)
    print(f"  Saved: {path}")


# =====================================================================
# 7. Main
# =====================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Causal validation via concept erasure")
    parser.add_argument("--model-name", type=str,
                       default="meta-llama/Llama-3.1-8B")
    parser.add_argument("--hs-dir", type=str, required=True,
                       help="Directory with cached localizer hidden states")
    parser.add_argument("--results-dir", type=str, required=True)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=500)
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument("--direction-method", type=str, default="mean_diff",
                       choices=["mean_diff", "leace"],
                       help="Method to compute erasure direction")
    parser.add_argument("--skip-per-layer", action="store_true",
                       help="Skip per-layer sweep (saves time)")
    parser.add_argument("--skip-window", action="store_true",
                       help="Skip window sweep")
    parser.add_argument("--window-size", type=int, default=2)
    args = parser.parse_args()

    import yaml
    if args.config:
        with open(args.config) as f:
            config = yaml.safe_load(f)
    else:
        config = {
            "data": {"language": {
                "alkhamissi_stimuli_path": "data/stimuli/language/"}},
        }

    results_dir = os.path.join(args.results_dir,
                              f"causal_leace_{args.direction_method}")
    os.makedirs(results_dir, exist_ok=True)

    print("=" * 70)
    print("CAUSAL VALIDATION VIA CONCEPT ERASURE")
    print(f"  Direction method: {args.direction_method}")
    print("=" * 70)

    # Compute erasure directions from cached hidden states
    print("\n  Computing erasure directions...")
    if args.direction_method == "leace":
        directions = compute_leace_directions(args.hs_dir)
    else:
        directions = compute_erasure_directions(args.hs_dir)

    # Verify directions are not trivial
    for cat in directions:
        norms = [np.linalg.norm(directions[cat][l])
                for l in directions[cat]]
        print(f"    {cat}: {len(norms)} layers, "
              f"norm range [{min(norms):.4f}, {max(norms):.4f}]")

    # Save directions for reproducibility
    dir_save = {cat: {str(l): d.tolist()
                     for l, d in cat_dirs.items()}
               for cat, cat_dirs in directions.items()}
    save_results(dir_save, os.path.join(results_dir, "directions.json"))

    # Load model
    print("\n  Loading model...")
    from extraction.hidden_states import load_model_and_tokenizer
    model, tokenizer = load_model_and_tokenizer(
        args.model_name, dtype=args.dtype)

    # Load eval data
    print("\n  Loading evaluation data...")
    eval_data = load_all_eval_data(config,
                                   max_per_domain=args.max_eval_samples)

    # Baseline
    print("\n  Computing baseline...")
    t0 = time.time()
    baseline = evaluate_all_domains(model, tokenizer, eval_data)
    t_base = time.time() - t0
    print(f"  Baseline ({t_base:.0f}s):")
    for d in DOMAINS:
        if d in baseline:
            print(f"    {d}: {baseline[d]:.4f}")

    # Experiment 1: All-layer erasure
    all_layer_results = run_all_layer_erasure(
        model, tokenizer, directions, eval_data, baseline)
    save_results(all_layer_results,
                os.path.join(results_dir, "all_layer_erasure.json"))

    # Experiment 2: Per-layer sweep
    if not args.skip_per_layer:
        per_layer_results = run_per_layer_sweep(
            model, tokenizer, directions, eval_data, baseline)
        save_results(per_layer_results,
                    os.path.join(results_dir, "per_layer_sweep.json"))

    # Experiment 3: Window sweep
    if not args.skip_window:
        window_results = run_window_sweep(
            model, tokenizer, directions, eval_data, baseline,
            window=args.window_size)
        save_results(window_results,
                    os.path.join(results_dir, "window_sweep.json"))

    print("\n" + "=" * 70)
    print("CONCEPT ERASURE COMPLETE")
    print(f"  Results: {results_dir}")
    print("=" * 70)

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()