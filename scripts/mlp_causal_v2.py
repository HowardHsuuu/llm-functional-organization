#!/usr/bin/env python3
"""
MLP Causal Validation Pipeline v2 — Task-Specific Metrics

Complete 4×4 double-dissociation test with domain-appropriate evaluation:
  - Language:  BLiMP minimal-pair accuracy (grammatical > ungrammatical)
  - Reasoning: ARC-Challenge accuracy (correct answer letter logit)
  - Emotion:   GoEmotions classification accuracy (correct emotion label)
  - ToM:       ExploreToM accuracy (correct answer token)

Pipeline:
  1. Load M1 localization results (peak layers + selective neurons per layer)
  2. For each ablation domain × each k% × (specific + N random):
       Ablate neurons → evaluate ALL 4 domains with task-specific accuracy
  3. Save full 4D tensor: [ablation_domain, k, eval_domain, specific_vs_random]
  4. Print 4×4 matrices at each k, plus sweep curves

Usage:
    PYTHONPATH=/root/brain-like-eval HF_DATASETS_CACHE=/tmp/fresh_cache \
    python scripts/mlp_causal_v2.py \
        --model-name "meta-llama/Llama-3.1-8B" \
        --results-dir "outputs/results/Llama-3.1-8B_n500" \
        --config configs/models/llama31_8b.yaml \
        --max-eval-samples 200 \
        --n-random 5
"""

import os, gc, json, argparse, time
import numpy as np
from typing import Dict, List, Tuple, Optional
import torch
from functools import lru_cache


# =================================================================
# 1. Task-Specific Evaluation Metrics
# =================================================================

def eval_language_blimp(model, tokenizer, items: List[dict], max_length=512) -> float:
    """
    BLiMP minimal-pair accuracy.
    Each item: {"good": str, "bad": str}
    Accuracy = fraction where P(good) > P(bad).
    P(sentence) = exp(-loss * n_tokens).
    """
    correct = 0
    total = 0
    device = next(model.parameters()).device

    for item in items:
        good_text = item["good"]
        bad_text = item["bad"]

        losses = []
        for text in [good_text, bad_text]:
            inputs = tokenizer(text, return_tensors="pt", truncation=True,
                             max_length=max_length).to(device)
            with torch.no_grad():
                out = model(**inputs, labels=inputs["input_ids"])
                losses.append(out.loss.item())

        # Lower loss = higher probability = model prefers it
        if losses[0] < losses[1]:
            correct += 1
        total += 1

    return correct / total if total > 0 else 0.0


def eval_reasoning_arc(model, tokenizer, items: List[dict], max_length=512) -> float:
    """
    ARC-Challenge accuracy via logit comparison.
    Each item: {"prompt": str, "choices": [str], "correct_idx": int}
    Accuracy = fraction where argmax logit over choice tokens == correct.
    """
    correct = 0
    total = 0
    device = next(model.parameters()).device

    for item in items:
        prompt = item["prompt"]
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                         max_length=max_length).to(device)

        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits[0, -1, :]  # last token logits

        # Get logits for each choice letter token
        choice_logits = []
        for letter in item["choice_letters"]:
            token_ids = tokenizer.encode(f" {letter}", add_special_tokens=False)
            if token_ids:
                choice_logits.append(logits[token_ids[0]].item())
            else:
                choice_logits.append(float("-inf"))

        predicted = np.argmax(choice_logits)
        if predicted == item["correct_idx"]:
            correct += 1
        total += 1

    return correct / total if total > 0 else 0.0


def eval_emotion_classification(model, tokenizer, items: List[dict], max_length=512) -> float:
    """
    GoEmotions classification accuracy.
    Each item: {"prompt": str, "label_tokens": [str], "correct_idx": int}
    We format: "Text: {text}\nThe emotion expressed is:"
    Then compare logits for each emotion label token.
    """
    correct = 0
    total = 0
    device = next(model.parameters()).device

    for item in items:
        prompt = item["prompt"]
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                         max_length=max_length).to(device)

        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits[0, -1, :]

        label_logits = []
        for label_tok in item["label_tokens"]:
            token_ids = tokenizer.encode(f" {label_tok}", add_special_tokens=False)
            if token_ids:
                label_logits.append(logits[token_ids[0]].item())
            else:
                label_logits.append(float("-inf"))

        predicted = np.argmax(label_logits)
        if predicted == item["correct_idx"]:
            correct += 1
        total += 1

    return correct / total if total > 0 else 0.0


def eval_tom_accuracy(model, tokenizer, items: List[dict], max_length=512) -> float:
    """
    ExploreToM accuracy.
    Each item: {"prompt": str, "correct_first_token": str}
    Accuracy = fraction where model's top-1 generated token matches expected.
    We use a softer metric: check if correct token is in top-5 predictions.
    """
    correct = 0
    total = 0
    device = next(model.parameters()).device

    for item in items:
        prompt = item["prompt"]
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                         max_length=max_length).to(device)

        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits[0, -1, :]

        # Get correct token id
        correct_token = item["correct_first_token"]
        correct_ids = tokenizer.encode(correct_token, add_special_tokens=False)
        if not correct_ids:
            continue

        # Check if correct token is the top prediction (strict)
        # or in top-5 (lenient)
        top5 = torch.topk(logits, 5).indices.tolist()
        if correct_ids[0] in top5:
            correct += 1
        total += 1

    return correct / total if total > 0 else 0.0


# =================================================================
# 2. Evaluation Data Loaders (task-specific format)
# =================================================================

def load_all_eval_data(config, max_per_domain=200, seed=42) -> Dict[str, List[dict]]:
    """Load evaluation data in task-specific format for each domain."""
    from datasets import load_dataset
    import random, csv, glob
    random.seed(seed)

    eval_data = {}

    # --- Language: BLiMP minimal pairs ---
    print("  Loading Language eval (BLiMP)...")
    try:
        ds = load_dataset("nyu-mll/blimp", "adjunct_island", split="train")
        items = []
        for ex in ds:
            items.append({
                "good": ex["sentence_good"],
                "bad": ex["sentence_bad"],
            })
        # Also load a few more phenomena for diversity
        for phenom in ["anaphor_gender_agreement", "determiner_noun_agreement_1",
                       "existential_there_quantifier_raising", "sentential_negation_npi_scope"]:
            try:
                ds2 = load_dataset("nyu-mll/blimp", phenom, split="train")
                for ex in ds2:
                    items.append({"good": ex["sentence_good"], "bad": ex["sentence_bad"]})
            except:
                pass
        random.shuffle(items)
        eval_data["language"] = items[:max_per_domain]
        print(f"    {len(eval_data['language'])} BLiMP minimal pairs")
    except Exception as e:
        print(f"    [SKIP] BLiMP: {e}")
        # Fallback: use langloc stimuli as sentence vs nonword pairs
        stimuli_dir = config["data"]["language"].get("alkhamissi_stimuli_path", "data/stimuli/language/")
        items = []
        sentences, nonwords = [], []
        for csv_path in sorted(glob.glob(os.path.join(stimuli_dir, "langloc_fmri_*.csv"))):
            with open(csv_path) as f:
                reader = csv.reader(f); next(reader)
                for row in reader:
                    words = [w.strip().lower() for w in row[1:-1]]
                    text = " ".join(words)
                    if row[-1].strip() == "S":
                        sentences.append(text)
                    else:
                        nonwords.append(text)
        for s, n in zip(sentences, nonwords):
            items.append({"good": s, "bad": n})
        random.shuffle(items)
        eval_data["language"] = items[:max_per_domain]
        print(f"    {len(eval_data['language'])} sentence/nonword pairs (fallback)")

    # --- Reasoning: ARC-Challenge ---
    print("  Loading Reasoning eval (ARC-Challenge)...")
    try:
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        items = []
        for ex in ds:
            choices = ex["choices"]
            labels = choices["label"]
            texts = choices["text"]
            answer_key = ex["answerKey"]
            if len(labels) < 2:
                continue
            choice_str = "  ".join(f"{l}) {t}" for l, t in zip(labels, texts))
            prompt = f"Answer the following question.\nQuestion: {ex['question']}\n{choice_str}\nYour answer is:"
            correct_idx = labels.index(answer_key) if answer_key in labels else 0
            items.append({
                "prompt": prompt,
                "choice_letters": labels,
                "correct_idx": correct_idx,
            })
        random.shuffle(items)
        eval_data["reasoning"] = items[:max_per_domain]
        print(f"    {len(eval_data['reasoning'])} ARC-Challenge items")
    except Exception as e:
        print(f"    [SKIP] ARC: {e}")
        eval_data["reasoning"] = []

    # --- Emotion: GoEmotions classification ---
    print("  Loading Emotion eval (GoEmotions)...")
    EMOTION_LABELS = [
        "admiration", "amusement", "anger", "annoyance", "approval",
        "caring", "confusion", "curiosity", "desire", "disappointment",
        "disapproval", "disgust", "embarrassment", "excitement", "fear",
        "gratitude", "grief", "joy", "love", "nervousness",
        "optimism", "pride", "realization", "relief", "remorse",
        "sadness", "surprise"
    ]
    try:
        ds = load_dataset("google-research-datasets/go_emotions", "simplified", split="test")
        items = []
        for ex in ds:
            label_ids = ex["labels"]
            if len(label_ids) != 1 or label_ids[0] >= len(EMOTION_LABELS):
                continue
            if label_ids[0] == 27:  # neutral
                continue
            emotion = EMOTION_LABELS[label_ids[0]]
            prompt = f'Text: "{ex["text"]}"\nThe emotion expressed in this text is:'
            items.append({
                "prompt": prompt,
                "label_tokens": EMOTION_LABELS,
                "correct_idx": label_ids[0],
            })
        random.shuffle(items)
        eval_data["emotion"] = items[:max_per_domain]
        print(f"    {len(eval_data['emotion'])} GoEmotions items")
    except Exception as e:
        print(f"    [SKIP] GoEmotions: {e}")
        eval_data["emotion"] = []

    # --- ToM: ExploreToM ---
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
            items.append({
                "prompt": prompt,
                "correct_first_token": first_token,
                "full_answer": answer,
            })
        random.shuffle(items)
        eval_data["tom"] = items[:max_per_domain]
        print(f"    {len(eval_data['tom'])} ExploreToM items")
    except Exception as e:
        print(f"    [SKIP] ExploreToM: {e}")
        eval_data["tom"] = []

    return eval_data


# =================================================================
# 3. MLP Ablation Hook (same as v1, register_forward_pre_hook)
# =================================================================

class MLPAblationHook:
    def __init__(self, model):
        self.model = model
        self.handles = []

    def _get_down_projs(self):
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return {i: self.model.model.layers[i].mlp.down_proj
                    for i in range(self.model.config.num_hidden_layers)}
        raise ValueError("Unsupported architecture")

    def attach(self, ablation_map: Dict[int, List[int]]):
        self.detach()
        down_projs = self._get_down_projs()
        for layer_idx, neurons in ablation_map.items():
            if not neurons:
                continue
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


# =================================================================
# 4. Unified Evaluation Function
# =================================================================

DOMAINS = ["language", "reasoning", "emotion", "tom"]

EVAL_FNS = {
    "language": eval_language_blimp,
    "reasoning": eval_reasoning_arc,
    "emotion": eval_emotion_classification,
    "tom": eval_tom_accuracy,
}


def evaluate_all_domains(model, tokenizer, eval_data: Dict[str, List[dict]]) -> Dict[str, float]:
    """Evaluate all 4 domains with task-specific metrics. Returns {domain: accuracy}."""
    results = {}
    for domain in DOMAINS:
        items = eval_data.get(domain, [])
        if not items:
            results[domain] = 0.0
            continue
        results[domain] = EVAL_FNS[domain](model, tokenizer, items)
    return results


# =================================================================
# 5. Main Pipeline
# =================================================================

def run_full_pipeline(
    model, tokenizer,
    mlp_localization: Dict,
    eval_data: Dict[str, List[dict]],
    k_percents: List[float] = None,
    n_random: int = 5,
    seed: int = 42,
) -> Dict:
    """
    Full 4×4 causal validation with sweep.

    For each ablation domain × k% × (specific + n_random):
        Ablate neurons at peak layer → evaluate all 4 domains

    Returns nested dict with all results.
    """
    rng = np.random.RandomState(seed)
    intermediate_size = model.config.intermediate_size

    if k_percents is None:
        k_percents = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]

    k_neurons = [max(1, int(intermediate_size * p / 100)) for p in k_percents]

    print("\n" + "=" * 70)
    print("FULL CAUSAL VALIDATION PIPELINE")
    print("=" * 70)
    print(f"  Intermediate size: {intermediate_size}")
    print(f"  k percents: {k_percents}")
    print(f"  k neurons:  {k_neurons}")
    print(f"  Random runs per k: {n_random}")
    print(f"  Eval samples: {', '.join(f'{d}={len(eval_data.get(d,[]))}' for d in DOMAINS)}")

    # --- Baseline (no ablation) ---
    print("\n  Computing baseline (no ablation)...")
    t0 = time.time()
    baseline = evaluate_all_domains(model, tokenizer, eval_data)
    t_baseline = time.time() - t0
    print(f"  Baseline ({t_baseline:.0f}s):")
    for d in DOMAINS:
        print(f"    {d}: {baseline[d]:.4f}")

    # Estimate total time
    n_evals = len(DOMAINS) * len(k_neurons) * (1 + n_random) + len(k_neurons) * n_random
    est_time = n_evals * t_baseline / 4  # rough: each eval ≈ 1 domain's time
    print(f"\n  Estimated total time: ~{est_time/3600:.1f} hours")

    # --- Main sweep ---
    all_results = {
        "baseline": baseline,
        "k_percents": k_percents,
        "k_neurons": k_neurons,
        "n_random": n_random,
        "sweep": {},
    }

    for ablate_domain in DOMAINS:
        if ablate_domain not in mlp_localization:
            print(f"\n  [SKIP] {ablate_domain}: no localization data")
            continue

        peak_layer = mlp_localization[ablate_domain]["peak_layer"]
        all_selected = mlp_localization[ablate_domain]["per_layer"][peak_layer]["selected_neurons"]

        print(f"\n{'='*70}")
        print(f"  ABLATING: {ablate_domain.upper()} (peak layer {peak_layer}, "
              f"{len(all_selected)} total selective neurons)")
        print(f"{'='*70}")

        domain_results = {"peak_layer": peak_layer}

        for ki, (kp, kn) in enumerate(zip(k_percents, k_neurons)):
            print(f"\n  --- k={kp}% ({kn} neurons) ---")

            # Domain-specific neurons (top-k by t-value ranking)
            neurons_specific = all_selected[:kn] if kn <= len(all_selected) else all_selected
            actual_k = len(neurons_specific)

            # Evaluate with specific ablation
            hook = MLPAblationHook(model)
            hook.attach({peak_layer: neurons_specific})
            t0 = time.time()
            specific_acc = evaluate_all_domains(model, tokenizer, eval_data)
            hook.detach()
            t_eval = time.time() - t0

            # Evaluate with random ablations
            random_accs = []
            for r in range(n_random):
                rand_neurons = rng.choice(intermediate_size, actual_k, replace=False).tolist()
                hook_r = MLPAblationHook(model)
                hook_r.attach({peak_layer: rand_neurons})
                rand_acc = evaluate_all_domains(model, tokenizer, eval_data)
                hook_r.detach()
                random_accs.append(rand_acc)

            # Compute summary
            random_mean = {d: np.mean([r[d] for r in random_accs]) for d in DOMAINS}
            random_std = {d: np.std([r[d] for r in random_accs]) for d in DOMAINS}

            # Print row
            print(f"  {'':>12s} | {'baseline':>8s} {'specific':>8s} {'random':>8s} {'Δspec':>8s} {'Δrand':>8s}")
            print(f"  {'-'*12}-+-{'-'*48}")
            for ed in DOMAINS:
                bl = baseline[ed]
                sp = specific_acc[ed]
                rm = random_mean[ed]
                d_sp = sp - bl
                d_rm = rm - bl
                marker = " <--" if ed == ablate_domain else ""
                print(f"  {ed:>12s} | {bl:8.4f} {sp:8.4f} {rm:8.4f} {d_sp:+8.4f} {d_rm:+8.4f}{marker}")

            # Store
            domain_results[f"k_{kp}"] = {
                "k_percent": kp,
                "k_neurons": actual_k,
                "specific": specific_acc,
                "random_mean": {d: float(random_mean[d]) for d in DOMAINS},
                "random_std": {d: float(random_std[d]) for d in DOMAINS},
                "random_all": random_accs,
                "eval_time_seconds": t_eval,
            }

        all_results["sweep"][ablate_domain] = domain_results

    # --- Print summary 4×4 matrices at key k values ---
    print("\n" + "=" * 70)
    print("SUMMARY: 4×4 Accuracy Drop Matrices")
    print("=" * 70)

    for kp in [1.0, 5.0, 10.0]:
        kn = max(1, int(intermediate_size * kp / 100))
        print(f"\n  k = {kp}% ({kn} neurons) — SPECIFIC ablation:")
        print(f"  {'ablate →':>12s} |" + "".join(f" {d[:8]:>8s}" for d in DOMAINS))
        print(f"  {'-'*12}-+-{'-'*40}")
        for ad in DOMAINS:
            if ad not in all_results["sweep"]:
                continue
            key = f"k_{kp}"
            if key not in all_results["sweep"][ad]:
                continue
            row = all_results["sweep"][ad][key]
            row_str = f"  {ad[:12]:>12s} |"
            for ed in DOMAINS:
                drop = row["specific"].get(ed, 0) - baseline.get(ed, 0)
                row_str += f" {drop:+8.4f}"
            print(row_str)

        print(f"\n  k = {kp}% ({kn} neurons) — RANDOM ablation (mean):")
        print(f"  {'ablate →':>12s} |" + "".join(f" {d[:8]:>8s}" for d in DOMAINS))
        print(f"  {'-'*12}-+-{'-'*40}")
        for ad in DOMAINS:
            if ad not in all_results["sweep"]:
                continue
            key = f"k_{kp}"
            if key not in all_results["sweep"][ad]:
                continue
            row = all_results["sweep"][ad][key]
            row_str = f"  {ad[:12]:>12s} |"
            for ed in DOMAINS:
                drop = row["random_mean"].get(ed, 0) - baseline.get(ed, 0)
                row_str += f" {drop:+8.4f}"
            print(row_str)

    return all_results


# =================================================================
# 6. Also run on residual stream (Exp 8 style counterfactual)
#    with task-specific metrics
# =================================================================

def run_residual_stream_counterfactual(
    model, tokenizer,
    localizer_hs: Dict[str, np.ndarray],
    eval_data: Dict[str, List[dict]],
) -> Dict:
    """
    Exp 8 counterfactual patching with task-specific metrics.
    For each domain, patch the domain direction with control mean,
    then evaluate all 4 domains with accuracy metrics.
    """
    print("\n" + "=" * 70)
    print("RESIDUAL STREAM COUNTERFACTUAL PATCHING (task-specific metrics)")
    print("=" * 70)

    num_layers = list(localizer_hs.values())[0].shape[1]

    # Get transformer layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        tf_layers = model.model.layers
    else:
        print("  [SKIP] Cannot find transformer layers")
        return {}

    # Baseline
    print("  Computing baseline...")
    baseline = evaluate_all_domains(model, tokenizer, eval_data)
    for d in DOMAINS:
        print(f"    {d}: {baseline[d]:.4f}")

    results = {"baseline": baseline}

    for ablate_domain in DOMAINS:
        t_key = f"{ablate_domain}_target"
        c_key = f"{ablate_domain}_control"
        if t_key not in localizer_hs or c_key not in localizer_hs:
            continue

        print(f"\n  --- Counterfactual patching: {ablate_domain} ---")

        # Compute per-layer patch info
        patch_info = {}
        for layer in range(num_layers):
            t_mean = localizer_hs[t_key][:, layer, :].mean(axis=0)
            c_mean = localizer_hs[c_key][:, layer, :].mean(axis=0)
            d = t_mean - c_mean
            norm = np.linalg.norm(d)
            d_unit = d / norm if norm > 1e-10 else d
            ctrl_proj = float(np.dot(c_mean, d_unit))
            patch_info[layer] = {
                "direction": torch.tensor(d_unit, dtype=torch.float32),
                "ctrl_proj": ctrl_proj,
            }

        # Attach hooks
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

        # Evaluate
        patched_acc = evaluate_all_domains(model, tokenizer, eval_data)

        for h in handles:
            h.remove()

        # Print
        for ed in DOMAINS:
            drop = patched_acc[ed] - baseline[ed]
            marker = " <--" if ed == ablate_domain else ""
            print(f"    {ed}: {baseline[ed]:.4f} → {patched_acc[ed]:.4f} (Δ={drop:+.4f}){marker}")

        results[ablate_domain] = {
            "patched": patched_acc,
            "drops": {ed: patched_acc[ed] - baseline[ed] for ed in DOMAINS},
        }

    # Summary matrix
    print(f"\n  Counterfactual Patching 4×4 (accuracy drop):")
    print(f"  {'patch →':>12s} |" + "".join(f" {d[:8]:>8s}" for d in DOMAINS))
    print(f"  {'-'*12}-+-{'-'*40}")
    for ad in DOMAINS:
        if ad not in results or ad == "baseline":
            continue
        row_str = f"  {ad[:12]:>12s} |"
        for ed in DOMAINS:
            drop = results[ad]["drops"].get(ed, 0)
            row_str += f" {drop:+8.4f}"
        print(row_str)

    return results


# =================================================================
# 7. Utilities
# =================================================================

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


# =================================================================
# 8. Main
# =================================================================

def main():
    parser = argparse.ArgumentParser(description="MLP Causal Validation v2 — Task-Specific Metrics")
    parser.add_argument("--model-name", type=str, default="meta-llama/Llama-3.1-8B")
    parser.add_argument("--results-dir", type=str, required=True)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=200)
    parser.add_argument("--n-random", type=int, default=5)
    parser.add_argument("--random-init", action="store_true")
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument("--skip-mlp", action="store_true", help="Skip MLP ablation, only do residual stream")
    parser.add_argument("--skip-residual", action="store_true", help="Skip residual stream counterfactual")
    args = parser.parse_args()

    import yaml
    if args.config:
        with open(args.config) as f:
            config = yaml.safe_load(f)
    else:
        config = {
            "data": {"language": {"alkhamissi_stimuli_path": "data/stimuli/language/"}},
            "prompts": {"language": 'Read the following sentence: "{text}"',
                        "emotion": 'Read the following text: "{text}"'},
        }

    results_dir = os.path.join(args.results_dir, "causal_v2")
    os.makedirs(results_dir, exist_ok=True)

    print("=" * 70)
    print("D3 CAUSAL VALIDATION v2 — TASK-SPECIFIC METRICS")
    print("=" * 70)
    print(f"  Model: {args.model_name}")
    print(f"  Max eval samples: {args.max_eval_samples}")
    print(f"  Random runs: {args.n_random}")

    # Load model
    print("\n  Loading model...")
    from extraction.hidden_states import load_model_and_tokenizer
    model, tokenizer = load_model_and_tokenizer(
        args.model_name, dtype=args.dtype, random_init=args.random_init
    )

    # Load eval data
    print("\n  Loading evaluation data...")
    eval_data = load_all_eval_data(config, max_per_domain=args.max_eval_samples)

    # --- MLP Ablation Pipeline ---
    if not args.skip_mlp:
        # Load M1 localization results
        m1_path = os.path.join(args.results_dir, "mlp_causal", "exp_m1_localization.json")
        if os.path.exists(m1_path):
            with open(m1_path) as f:
                mlp_loc = json.load(f)
            for cat in mlp_loc:
                mlp_loc[cat]["peak_layer"] = int(mlp_loc[cat]["peak_layer"])
                mlp_loc[cat]["per_layer"] = {int(k): v for k, v in mlp_loc[cat]["per_layer"].items()}
            print(f"\n  Loaded M1 localization:")
            for cat in mlp_loc:
                print(f"    {cat}: peak layer {mlp_loc[cat]['peak_layer']}, "
                      f"mean t = {mlp_loc[cat].get('peak_mean_t', '?')}")
        else:
            print(f"\n  [ERROR] M1 results not found at {m1_path}")
            print("  Run mlp_causal.py --experiments M1 first.")
            return

        mlp_results = run_full_pipeline(
            model, tokenizer, mlp_loc, eval_data,
            n_random=args.n_random,
        )
        save_results(mlp_results, os.path.join(results_dir, "mlp_sweep_taskmetric.json"))

    # --- Residual Stream Counterfactual ---
    if not args.skip_residual:
        # Load localizer hidden states
        hs_dir = os.path.join(os.path.dirname(args.results_dir),
                              "hidden_states", "Llama-3.1-8B_n500")
        # Try multiple paths
        for try_dir in [hs_dir,
                        args.results_dir.replace("/results/", "/hidden_states/").rstrip("/"),
                        "outputs/hidden_states/Llama-3.1-8B_n500"]:
            if os.path.exists(os.path.join(try_dir, "language_target_hidden_states.npy")):
                hs_dir = try_dir
                break

        localizer_hs = {}
        for cat in DOMAINS:
            for suffix in ["target", "control"]:
                key = f"{cat}_{suffix}"
                path = os.path.join(hs_dir, f"{key}_hidden_states.npy")
                if os.path.exists(path):
                    localizer_hs[key] = np.load(path)
                    print(f"  Loaded {key}: {localizer_hs[key].shape}")

        if localizer_hs:
            res_results = run_residual_stream_counterfactual(
                model, tokenizer, localizer_hs, eval_data,
            )
            save_results(res_results, os.path.join(results_dir, "residual_counterfactual_taskmetric.json"))
        else:
            print("  [SKIP] No localizer hidden states found for residual stream analysis")

    print("\n" + "=" * 70)
    print("CAUSAL VALIDATION v2 COMPLETE")
    print("=" * 70)
    print(f"  Results: {results_dir}/")

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()