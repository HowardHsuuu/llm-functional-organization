#!/usr/bin/env python3
"""
Experiment 1: Layer-Matched Random Control

Tests whether reasoning/attn_head selectivity (6.3x) is a head-level effect
or a layer-level effect.

Three conditions:
  A) Specific reasoning heads (from v4 localization) — already have results
  B) Random heads in SAME layers as reasoning heads — layer-matched control
  C) Random heads in ANY layers — original random baseline (already have results)

If B ≈ A: selectivity is a layer effect (those layers are generally important)
If B ≈ C: selectivity is a head effect (specific heads matter, not layers)

Also does the same for ToM/attn_head.

Usage:
    PYTHONPATH=/root/brain-like-eval:/root/brain-like-eval/scripts \
    python scripts/exp1_layer_matched.py \
        --model-name "meta-llama/Llama-3.1-8B" \
        --results-dir "outputs/results/Llama-3.1-8B_n500" \
        --max-eval-samples 500 \
        --n-random 10
"""

import os, json, argparse, time, gc
import numpy as np
import torch

DOMAINS = ["language", "reasoning", "emotion", "tom"]


def load_eval_data(max_per_domain=500, seed=42):
    from datasets import load_dataset
    import random
    random.seed(seed)
    eval_data = {}

    print("  Loading BLiMP...")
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

    print("  Loading ARC...")
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    items = []
    for ex in ds:
        choices = ex["choices"]
        labels, texts = choices["label"], choices["text"]
        if len(labels) < 2: continue
        choice_str = "  ".join(f"{l}) {t}" for l, t in zip(labels, texts))
        prompt = (f"Answer the following question.\n"
                 f"Question: {ex['question']}\n{choice_str}\n"
                 f"Your answer is:")
        correct_idx = labels.index(ex["answerKey"]) if ex["answerKey"] in labels else 0
        items.append({"prompt": prompt, "choice_letters": labels,
                     "correct_idx": correct_idx})
    random.shuffle(items)
    eval_data["reasoning"] = items[:max_per_domain]

    EMOTION_LABELS = [
        "admiration", "amusement", "anger", "annoyance", "approval", "caring",
        "confusion", "curiosity", "desire", "disappointment", "disapproval",
        "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
        "joy", "love", "nervousness", "optimism", "pride", "realization",
        "relief", "remorse", "sadness", "surprise"
    ]
    print("  Loading GoEmotions...")
    ds = load_dataset("google-research-datasets/go_emotions", "simplified", split="test")
    items = []
    for ex in ds:
        label_ids = ex["labels"]
        if len(label_ids) != 1 or label_ids[0] >= len(EMOTION_LABELS) or label_ids[0] == 27:
            continue
        prompt = f'Text: "{ex["text"]}"\nThe emotion expressed in this text is:'
        items.append({"prompt": prompt, "label_tokens": EMOTION_LABELS,
                     "correct_idx": label_ids[0]})
    random.shuffle(items)
    eval_data["emotion"] = items[:max_per_domain]

    print("  Loading ExploreToM...")
    ds = load_dataset("facebook/ExploreToM", split="train")
    items = []
    for ex in ds:
        story = ex.get("infilled_story", ex.get("story", ""))
        question = ex.get("question", "")
        answer = ex.get("expected_answer", ex.get("answer", ""))
        if not story or not question or not answer: continue
        prompt = f"{story}\nQuestion: {question}\nAnswer:"
        first_token = f" {answer.strip().split()[0]}"
        items.append({"prompt": prompt, "correct_first_token": first_token})
    random.shuffle(items)
    eval_data["tom"] = items[:max_per_domain]

    return eval_data


def eval_language(model, tokenizer, items):
    correct = 0
    device = next(model.parameters()).device
    for item in items:
        losses = []
        for text in [item["good"], item["bad"]]:
            inputs = tokenizer(text, return_tensors="pt", truncation=True,
                             max_length=512).to(device)
            with torch.no_grad():
                out = model(**inputs, labels=inputs["input_ids"])
                losses.append(out.loss.item())
        if losses[0] < losses[1]: correct += 1
    return correct / len(items)


def eval_reasoning(model, tokenizer, items):
    correct = 0
    device = next(model.parameters()).device
    for item in items:
        inputs = tokenizer(item["prompt"], return_tensors="pt", truncation=True,
                         max_length=512).to(device)
        with torch.no_grad():
            logits = model(**inputs).logits[0, -1, :]
        choice_logits = []
        for letter in item["choice_letters"]:
            tids = tokenizer.encode(f" {letter}", add_special_tokens=False)
            choice_logits.append(logits[tids[0]].item() if tids else float("-inf"))
        if np.argmax(choice_logits) == item["correct_idx"]: correct += 1
    return correct / len(items)


def eval_emotion(model, tokenizer, items):
    correct = 0
    device = next(model.parameters()).device
    for item in items:
        inputs = tokenizer(item["prompt"], return_tensors="pt", truncation=True,
                         max_length=512).to(device)
        with torch.no_grad():
            logits = model(**inputs).logits[0, -1, :]
        label_logits = []
        for label_tok in item["label_tokens"]:
            tids = tokenizer.encode(f" {label_tok}", add_special_tokens=False)
            label_logits.append(logits[tids[0]].item() if tids else float("-inf"))
        if np.argmax(label_logits) == item["correct_idx"]: correct += 1
    return correct / len(items)


def eval_tom(model, tokenizer, items):
    correct = total = 0
    device = next(model.parameters()).device
    for item in items:
        inputs = tokenizer(item["prompt"], return_tensors="pt", truncation=True,
                         max_length=512).to(device)
        with torch.no_grad():
            logits = model(**inputs).logits[0, -1, :]
        correct_ids = tokenizer.encode(item["correct_first_token"],
                                       add_special_tokens=False)
        if not correct_ids: continue
        top5 = torch.topk(logits, 5).indices.tolist()
        if correct_ids[0] in top5: correct += 1
        total += 1
    return correct / total if total > 0 else 0.0


EVAL_FNS = {
    "language": eval_language, "reasoning": eval_reasoning,
    "emotion": eval_emotion, "tom": eval_tom,
}


def evaluate_all(model, tokenizer, eval_data):
    return {d: EVAL_FNS[d](model, tokenizer, eval_data[d]) for d in DOMAINS}


def make_layer_matched_random(specific_map, n_heads_per_layer, rng):
    """Random heads in the SAME layers as specific map, same count per layer."""
    rand_map = {}
    for layer, heads in specific_map.items():
        n = len(heads)
        rand_heads = rng.choice(n_heads_per_layer, n, replace=False).tolist()
        rand_map[int(layer)] = rand_heads
    return rand_map


def make_global_random(n_heads_per_layer, n_layers, n_total, n_layers_used, rng):
    """Random heads in random layers (original v4 random baseline)."""
    rand_layers = rng.choice(n_layers, min(n_layers_used, n_layers), replace=False)
    rand_map = {}
    remaining = n_total
    per_layer = n_total // len(rand_layers)
    for i, rl in enumerate(rand_layers):
        n_this = per_layer if i < len(rand_layers) - 1 else remaining
        remaining -= per_layer
        n_this = min(n_this, n_heads_per_layer)
        rand_map[int(rl)] = rng.choice(n_heads_per_layer, n_this, replace=False).tolist()
    return rand_map


def run_experiment(model, tokenizer, eval_data, domain, loc_data, cm_data,
                   k_percent, n_random=10, seed=42):
    """Run layer-matched vs global random for one domain."""
    from mlp_causal_v3 import ComponentAblationHook

    rng = np.random.RandomState(seed)

    abl_maps = loc_data[domain]["attn_head"]["ablation_maps"]
    k_key = str(k_percent)
    specific_map = {int(l): units for l, units in abl_maps[k_key].items()}
    control_means = {int(l): v for l, v in
                    cm_data[domain]["attn_head"].items()}

    n_total = sum(len(v) for v in specific_map.values())
    n_layers_used = len(specific_map)
    n_heads = model.config.num_attention_heads
    n_layers = model.config.num_hidden_layers

    print(f"\n{'='*60}")
    print(f"  {domain}/attn_head k={k_percent}%")
    print(f"  {n_total} heads across {n_layers_used} layers")
    print(f"  Layers: {sorted(specific_map.keys())}")
    print(f"{'='*60}")

    # A) Specific ablation
    print(f"\n  [A] Specific ablation...")
    hook = ComponentAblationHook(model)
    hook.attach("attn_head", specific_map, control_means)
    specific_acc = evaluate_all(model, tokenizer, eval_data)
    hook.detach()

    # B) Layer-matched random
    print(f"\n  [B] Layer-matched random ({n_random} runs)...")
    lm_accs = []
    for r in range(n_random):
        rand_map = make_layer_matched_random(specific_map, n_heads, rng)
        hook = ComponentAblationHook(model)
        hook.attach("attn_head", rand_map, control_means)
        acc = evaluate_all(model, tokenizer, eval_data)
        hook.detach()
        lm_accs.append(acc)
        if (r + 1) % 5 == 0:
            print(f"    run {r+1}/{n_random}")

    lm_mean = {d: np.mean([a[d] for a in lm_accs]) for d in DOMAINS}
    lm_std = {d: np.std([a[d] for a in lm_accs]) for d in DOMAINS}

    # C) Global random
    print(f"\n  [C] Global random ({n_random} runs)...")
    gr_accs = []
    for r in range(n_random):
        rand_map = make_global_random(n_heads, n_layers, n_total,
                                      n_layers_used, rng)
        hook = ComponentAblationHook(model)
        hook.attach("attn_head", rand_map, control_means)
        acc = evaluate_all(model, tokenizer, eval_data)
        hook.detach()
        gr_accs.append(acc)
        if (r + 1) % 5 == 0:
            print(f"    run {r+1}/{n_random}")

    gr_mean = {d: np.mean([a[d] for a in gr_accs]) for d in DOMAINS}
    gr_std = {d: np.std([a[d] for a in gr_accs]) for d in DOMAINS}

    # Baseline (no ablation)
    baseline = evaluate_all(model, tokenizer, eval_data)

    # Print results
    print(f"\n  Results for {domain}/attn_head k={k_percent}%:")
    print(f"  {'':>12s} | {'base':>7s} {'spec':>7s} {'LM_rand':>7s} "
          f"{'G_rand':>7s} | {'Δspec':>7s} {'ΔLM':>7s} {'ΔG':>7s}")
    print(f"  {'-'*12}-+-{'-'*32}-+-{'-'*24}")

    for ed in DOMAINS:
        bl = baseline[ed]
        sp = specific_acc[ed]
        lm = lm_mean[ed]
        gr = gr_mean[ed]
        ds = sp - bl
        dl = lm - bl
        dg = gr - bl
        marker = " <--" if ed == domain else ""
        print(f"  {ed:>12s} | {bl:7.4f} {sp:7.4f} {lm:7.4f} "
              f"{gr:7.4f} | {ds:+7.4f} {dl:+7.4f} {dg:+7.4f}{marker}")

    # Key comparison
    target_spec = specific_acc[domain] - baseline[domain]
    target_lm = lm_mean[domain] - baseline[domain]
    target_gr = gr_mean[domain] - baseline[domain]

    print(f"\n  Key comparison on {domain}:")
    print(f"    Δ specific:          {target_spec:+.4f}")
    print(f"    Δ layer-matched rand:{target_lm:+.4f} (±{lm_std[domain]:.4f})")
    print(f"    Δ global rand:       {target_gr:+.4f} (±{gr_std[domain]:.4f})")

    if abs(target_lm) > 0.001:
        ratio_vs_lm = target_spec / target_lm
        print(f"    Ratio spec/LM_rand:  {ratio_vs_lm:.2f}x")
    if abs(target_gr) > 0.001:
        ratio_vs_gr = target_spec / target_gr
        print(f"    Ratio spec/G_rand:   {ratio_vs_gr:.2f}x")

    if abs(target_spec) > abs(target_lm) + 0.02:
        print(f"    → HEAD-LEVEL selectivity (specific > layer-matched)")
    elif abs(target_lm) > abs(target_gr) + 0.02:
        print(f"    → LAYER-LEVEL effect (layer-matched > global)")
    else:
        print(f"    → INCONCLUSIVE")

    return {
        "baseline": baseline,
        "specific": specific_acc,
        "layer_matched_mean": lm_mean,
        "layer_matched_std": lm_std,
        "layer_matched_all": lm_accs,
        "global_random_mean": gr_mean,
        "global_random_std": gr_std,
        "global_random_all": gr_accs,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", type=str,
                       default="meta-llama/Llama-3.1-8B")
    parser.add_argument("--results-dir", type=str, required=True)
    parser.add_argument("--max-eval-samples", type=int, default=500)
    parser.add_argument("--n-random", type=int, default=10)
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument("--k-percent", type=float, default=5.0)
    args = parser.parse_args()

    # Load localization data
    causal_dir = os.path.join(args.results_dir, "causal_v4")
    with open(os.path.join(causal_dir, "localization.json")) as f:
        loc_data = json.load(f)
    with open(os.path.join(causal_dir, "control_means.json")) as f:
        cm_data = json.load(f)

    # Load model
    print("Loading model...")
    from extraction.hidden_states import load_model_and_tokenizer
    model, tokenizer = load_model_and_tokenizer(
        args.model_name, dtype=args.dtype)

    # Load eval data
    print("Loading eval data...")
    eval_data = load_eval_data(max_per_domain=args.max_eval_samples)

    # Run for reasoning and ToM
    all_results = {}
    for domain in ["reasoning", "tom"]:
        results = run_experiment(
            model, tokenizer, eval_data, domain,
            loc_data, cm_data,
            k_percent=args.k_percent,
            n_random=args.n_random)
        all_results[domain] = results

    # Save
    save_path = os.path.join(causal_dir, "layer_matched_control.json")

    def convert(obj):
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return obj

    def deep(d):
        if isinstance(d, dict): return {str(k): deep(v) for k, v in d.items()}
        if isinstance(d, list): return [deep(v) for v in d]
        return convert(d)

    with open(save_path, "w") as f:
        json.dump(deep(all_results), f, indent=2)
    print(f"\nSaved: {save_path}")

    del model, tokenizer
    gc.collect()


if __name__ == "__main__":
    main()