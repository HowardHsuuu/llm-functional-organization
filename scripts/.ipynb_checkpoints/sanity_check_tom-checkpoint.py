#!/usr/bin/env python3
"""
Sanity check: Is the reasoning-ToM antagonism genuine?

After ablating reasoning-selective MLP neurons, ToM accuracy jumps from 0.24 to 0.61.
This script checks whether this is:
  (a) Genuine release of suppressed ToM ability, or
  (b) Artifact of output distribution shift that happens to match answers

Checks:
  1. Answer distribution: Are ExploreToM answers concentrated in few tokens?
  2. Prediction analysis: What does the model predict before/after ablation?
  3. Case-by-case: Look at specific items that flip from wrong→right

Usage:
    PYTHONPATH=/root/brain-like-eval \
    python scripts/sanity_check_tom.py \
        --model-name "meta-llama/Llama-3.1-8B" \
        --results-dir "outputs/results/Llama-3.1-8B_n500" \
        --config configs/models/llama31_8b.yaml \
        --max-eval-samples 500
"""

import os, json, argparse, gc
import numpy as np
from collections import Counter
import torch


def load_tom_eval_data(max_samples=500, seed=42):
    from datasets import load_dataset
    import random
    random.seed(seed)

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
            "full_answer": answer.strip(),
            "question": question,
        })
    random.shuffle(items)
    return items[:max_samples]


def analyze_answer_distribution(items, tokenizer):
    """Check if answers are concentrated in few tokens."""
    print("\n" + "=" * 60)
    print("CHECK 1: Answer Token Distribution")
    print("=" * 60)

    first_tokens = [item["correct_first_token"] for item in items]
    token_counts = Counter(first_tokens)

    print(f"\n  Total items: {len(items)}")
    print(f"  Unique first tokens: {len(token_counts)}")
    print(f"\n  Top 20 most common first tokens:")
    for tok, count in token_counts.most_common(20):
        pct = count / len(items) * 100
        tok_id = tokenizer.encode(tok, add_special_tokens=False)
        print(f"    '{tok}' (id={tok_id}): {count} ({pct:.1f}%)")

    # Cumulative coverage
    sorted_counts = sorted(token_counts.values(), reverse=True)
    cum = np.cumsum(sorted_counts)
    for threshold in [0.25, 0.50, 0.75, 0.90]:
        n_tokens = np.searchsorted(cum, threshold * len(items)) + 1
        print(f"\n  {threshold*100:.0f}% of answers covered by "
              f"top {n_tokens} tokens")

    # Full answer distribution
    full_answers = [item["full_answer"] for item in items]
    answer_counts = Counter(full_answers)
    print(f"\n  Unique full answers: {len(answer_counts)}")
    print(f"  Top 10 most common full answers:")
    for ans, count in answer_counts.most_common(10):
        pct = count / len(items) * 100
        print(f"    '{ans}': {count} ({pct:.1f}%)")


def get_predictions(model, tokenizer, items, max_length=512):
    """Get top-5 predictions for each item."""
    device = next(model.parameters()).device
    predictions = []

    for i, item in enumerate(items):
        inputs = tokenizer(item["prompt"], return_tensors="pt",
                          truncation=True, max_length=max_length).to(device)
        with torch.no_grad():
            logits = model(**inputs).logits[0, -1, :]

        top5_ids = torch.topk(logits, 5).indices.tolist()
        top5_tokens = [tokenizer.decode(tid) for tid in top5_ids]
        top5_logits = torch.topk(logits, 5).values.tolist()

        correct_ids = tokenizer.encode(item["correct_first_token"],
                                       add_special_tokens=False)
        correct_rank = -1
        if correct_ids:
            correct_logit = logits[correct_ids[0]].item()
            # Find rank
            correct_rank = (logits > correct_logit).sum().item()

        predictions.append({
            "top5_tokens": top5_tokens,
            "top5_ids": top5_ids,
            "top5_logits": top5_logits,
            "correct_token": item["correct_first_token"],
            "correct_in_top5": correct_ids[0] in top5_ids if correct_ids else False,
            "correct_rank": correct_rank,
            "full_answer": item["full_answer"],
            "question": item["question"],
        })

        if (i + 1) % 100 == 0:
            print(f"    {i+1}/{len(items)}")

    return predictions


def compare_predictions(baseline_preds, ablated_preds, items):
    """Compare predictions before and after ablation."""
    print("\n" + "=" * 60)
    print("CHECK 2: Prediction Comparison")
    print("=" * 60)

    # Overall stats
    base_correct = sum(1 for p in baseline_preds if p["correct_in_top5"])
    abl_correct = sum(1 for p in ablated_preds if p["correct_in_top5"])
    print(f"\n  Baseline correct (top-5): {base_correct}/{len(baseline_preds)} "
          f"({base_correct/len(baseline_preds)*100:.1f}%)")
    print(f"  Ablated correct (top-5):  {abl_correct}/{len(ablated_preds)} "
          f"({abl_correct/len(ablated_preds)*100:.1f}%)")

    # Flips
    wrong_to_right = []
    right_to_wrong = []
    both_right = []
    both_wrong = []

    for i, (bp, ap) in enumerate(zip(baseline_preds, ablated_preds)):
        if not bp["correct_in_top5"] and ap["correct_in_top5"]:
            wrong_to_right.append(i)
        elif bp["correct_in_top5"] and not ap["correct_in_top5"]:
            right_to_wrong.append(i)
        elif bp["correct_in_top5"] and ap["correct_in_top5"]:
            both_right.append(i)
        else:
            both_wrong.append(i)

    print(f"\n  Both correct:    {len(both_right)}")
    print(f"  Both wrong:      {len(both_wrong)}")
    print(f"  Wrong→Right:     {len(wrong_to_right)}")
    print(f"  Right→Wrong:     {len(right_to_wrong)}")

    # Top-1 prediction distribution before/after
    print(f"\n  Top-1 prediction distribution:")
    base_top1 = Counter(p["top5_tokens"][0] for p in baseline_preds)
    abl_top1 = Counter(p["top5_tokens"][0] for p in ablated_preds)

    print(f"\n  Baseline top-1 (top 10):")
    for tok, count in base_top1.most_common(10):
        print(f"    '{tok}': {count} ({count/len(baseline_preds)*100:.1f}%)")

    print(f"\n  Ablated top-1 (top 10):")
    for tok, count in abl_top1.most_common(10):
        print(f"    '{tok}': {count} ({count/len(ablated_preds)*100:.1f}%)")

    # Entropy of top-1 distribution
    def entropy(counter, n):
        probs = np.array(list(counter.values())) / n
        return -np.sum(probs * np.log2(probs + 1e-10))

    print(f"\n  Top-1 distribution entropy:")
    print(f"    Baseline: {entropy(base_top1, len(baseline_preds)):.2f} bits")
    print(f"    Ablated:  {entropy(abl_top1, len(ablated_preds)):.2f} bits")

    return wrong_to_right, right_to_wrong


def show_flip_examples(wrong_to_right, baseline_preds, ablated_preds,
                       items, n=10):
    """Show specific examples that flipped from wrong to right."""
    print("\n" + "=" * 60)
    print(f"CHECK 3: Wrong→Right Examples (showing {min(n, len(wrong_to_right))})")
    print("=" * 60)

    for idx in wrong_to_right[:n]:
        bp = baseline_preds[idx]
        ap = ablated_preds[idx]
        item = items[idx]

        print(f"\n  --- Item {idx} ---")
        print(f"  Question: {item['question'][:100]}...")
        print(f"  Correct answer: '{item['full_answer']}'")
        print(f"  Correct first token: '{bp['correct_token']}'")
        print(f"  Baseline top-5: {bp['top5_tokens']}")
        print(f"  Ablated top-5:  {ap['top5_tokens']}")
        print(f"  Baseline correct rank: {bp['correct_rank']}")
        print(f"  Ablated correct rank:  {ap['correct_rank']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", type=str,
                       default="meta-llama/Llama-3.1-8B")
    parser.add_argument("--results-dir", type=str, required=True)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=500)
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument("--k-percent", type=float, default=1.0)
    args = parser.parse_args()

    # Load eval data
    print("Loading ToM eval data...")
    items = load_tom_eval_data(max_samples=args.max_eval_samples)
    print(f"  {len(items)} ExploreToM items")

    # Load model
    print("\nLoading model...")
    from extraction.hidden_states import load_model_and_tokenizer
    model, tokenizer = load_model_and_tokenizer(
        args.model_name, dtype=args.dtype)

    # Check 1: Answer distribution
    analyze_answer_distribution(items, tokenizer)

    # Baseline predictions
    print("\n  Getting baseline predictions...")
    baseline_preds = get_predictions(model, tokenizer, items)

    # Load ablation map from v4 results
    causal_dir = os.path.join(args.results_dir, "causal_v4")
    loc_path = os.path.join(causal_dir, "localization.json")
    cm_path = os.path.join(causal_dir, "control_means.json")

    print(f"\n  Loading localization from {loc_path}...")
    with open(loc_path) as f:
        loc_data = json.load(f)
    with open(cm_path) as f:
        cm_data = json.load(f)

    # Get reasoning/mlp_intermediate ablation map at k%
    reas_mlp = loc_data["reasoning"]["mlp_intermediate"]
    k_key = str(args.k_percent)
    abl_map = reas_mlp["ablation_maps"][k_key]
    control_means = cm_data["reasoning"]["mlp_intermediate"]

    # Convert keys
    abl_map = {int(l): units for l, units in abl_map.items()}
    control_means = {int(l): v for l, v in control_means.items()}

    n_units = sum(len(v) for v in abl_map.values())
    n_layers = len(abl_map)
    print(f"  Ablation: reasoning/mlp_intermediate k={args.k_percent}%")
    print(f"  {n_units} units across {n_layers} layers")

    # Attach ablation hooks
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    # Import from causal_v4 or recreate hook
    from mlp_causal_v3 import ComponentAblationHook

    hook = ComponentAblationHook(model)
    hook.attach("mlp_intermediate", abl_map, control_means)

    # Ablated predictions
    print("\n  Getting ablated predictions...")
    ablated_preds = get_predictions(model, tokenizer, items)

    hook.detach()

    # Compare
    wrong_to_right, right_to_wrong = compare_predictions(
        baseline_preds, ablated_preds, items)

    # Show examples
    show_flip_examples(wrong_to_right, baseline_preds, ablated_preds, items)

    # Save results
    save_path = os.path.join(args.results_dir,
                            "sanity_check_reasoning_tom.json")
    results = {
        "baseline_accuracy": sum(1 for p in baseline_preds
                                if p["correct_in_top5"]) / len(baseline_preds),
        "ablated_accuracy": sum(1 for p in ablated_preds
                               if p["correct_in_top5"]) / len(ablated_preds),
        "n_wrong_to_right": len(wrong_to_right),
        "n_right_to_wrong": len(right_to_wrong),
        "wrong_to_right_indices": wrong_to_right[:50],
    }
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved: {save_path}")

    del model, tokenizer
    gc.collect()


if __name__ == "__main__":
    main()