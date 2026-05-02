#!/usr/bin/env python3
"""
Causal Validation v4 — Multi-Component Mean-Control Ablation

Tests functional selectivity across 4 computational substrates:
  1. Hidden state (residual stream, 4096 dims) — baseline control
  2. Per-head attention (o_proj input, 32 heads/layer) — relational computation
  3. Gate output (gate_proj output, pre-SiLU, 14336 neurons) — gating mechanism
  4. MLP intermediate (down_proj input, post-gate, 14336 neurons) — feature transform

Key design choices:
  - GLOBAL localization: t-test across ALL layers, rank globally, select top-k%
  - MEAN-CONTROL ablation: clamp to control-condition mean (not zero)
  - ALL-LAYER simultaneous ablation
  - TASK-SPECIFIC metrics: BLiMP, ARC, GoEmotions, ExploreToM accuracy
  - Gate vs MLP-intermediate comparison reveals whether gating implements selectivity

Usage:
    PYTHONPATH=/root/brain-like-eval HF_DATASETS_CACHE=/tmp/fresh_cache \
    python scripts/causal_v4.py \
        --model-name "meta-llama/Llama-3.1-8B" \
        --results-dir "outputs/results/Llama-3.1-8B_n500" \
        --config configs/models/llama31_8b.yaml \
        --max-eval-samples 500 \
        --n-random 5
"""

import os, gc, json, argparse, time, glob, csv
import numpy as np
from typing import Dict, List, Optional, Tuple
import torch
from scipy.stats import ttest_ind

DOMAINS = ["language", "reasoning", "emotion", "tom"]

COMPONENTS = ["hidden_state", "attn_head", "gate", "mlp_intermediate"]


# =====================================================================
# 1. Multi-Component Extraction
# =====================================================================

def extract_all_components(model, tokenizer, texts, batch_size=8, max_seq_length=512):
    """
    Single forward pass extracts all 4 components at every layer.

    Returns: {component_name: {layer_idx: np.ndarray (N, D)}}
      - hidden_state:     (N, 4096) per layer — decoder layer output[0]
      - attn_head:         (N, n_heads, head_dim) per layer — o_proj pre-hook input
      - gate:              (N, 14336) per layer — gate_proj output (pre-SiLU)
      - mlp_intermediate:  (N, 14336) per layer — down_proj pre-hook input
    """
    n_layers = model.config.num_hidden_layers
    results = {comp: {l: [] for l in range(n_layers)} for comp in COMPONENTS}
    n_batches = (len(texts) + batch_size - 1) // batch_size

    num_heads = model.config.num_attention_heads
    head_dim = model.config.hidden_size // num_heads

    for batch_idx in range(n_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, len(texts))
        batch_texts = texts[start:end]

        inputs = tokenizer(batch_texts, return_tensors="pt", padding=True,
                          truncation=True, max_length=max_seq_length)
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        seq_lengths = inputs["attention_mask"].sum(dim=1) - 1

        captured = {comp: {} for comp in COMPONENTS}
        handles = []

        for l in range(n_layers):
            layer_module = model.model.layers[l]

            # Hidden state: decoder layer output
            def make_hs_hook(layer_idx):
                def hook_fn(module, inp, output):
                    hs = output[0] if isinstance(output, tuple) else output
                    captured["hidden_state"][layer_idx] = hs.detach().cpu()
                return hook_fn
            handles.append(layer_module.register_forward_hook(make_hs_hook(l)))

            # Attention per-head: o_proj pre-hook input — shape (B, S, n_heads*head_dim)
            def make_attn_hook(layer_idx):
                def hook_fn(module, inp):
                    captured["attn_head"][layer_idx] = inp[0].detach().cpu()
                return hook_fn
            handles.append(layer_module.self_attn.o_proj.register_forward_pre_hook(
                make_attn_hook(l)))

            # Gate output: gate_proj forward hook — shape (B, S, intermediate_size)
            def make_gate_hook(layer_idx):
                def hook_fn(module, inp, output):
                    captured["gate"][layer_idx] = output.detach().cpu()
                return hook_fn
            handles.append(layer_module.mlp.gate_proj.register_forward_hook(
                make_gate_hook(l)))

            # MLP intermediate: down_proj pre-hook input — shape (B, S, intermediate_size)
            def make_mlp_hook(layer_idx):
                def hook_fn(module, inp):
                    captured["mlp_intermediate"][layer_idx] = inp[0].detach().cpu()
                return hook_fn
            handles.append(layer_module.mlp.down_proj.register_forward_pre_hook(
                make_mlp_hook(l)))

        with torch.no_grad():
            model(**inputs)

        for h in handles:
            h.remove()

        # Extract last-token activations
        for l in range(n_layers):
            for comp in COMPONENTS:
                if l not in captured[comp]:
                    continue
                tensor = captured[comp][l]
                batch_vals = []
                for i in range(tensor.shape[0]):
                    last_pos = int(seq_lengths[i].item())
                    val = tensor[i, last_pos, :]
                    if comp == "attn_head":
                        # Reshape to (n_heads, head_dim) for per-head analysis
                        val = val.view(num_heads, head_dim)
                    batch_vals.append(val.numpy())
                results[comp][l].append(np.stack(batch_vals, axis=0))

        if (batch_idx + 1) % 20 == 0:
            print(f"    Batch {batch_idx+1}/{n_batches}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Concatenate
    final = {comp: {} for comp in COMPONENTS}
    for comp in COMPONENTS:
        for l in range(n_layers):
            if results[comp][l]:
                final[comp][l] = np.concatenate(results[comp][l], axis=0)
    return final


# =====================================================================
# 2. Global Localization (per component)
# =====================================================================

def localize_component(target_acts, control_acts, component_name, top_k_percents=None):
    """
    Global t-test localization for one component across all layers.

    For attn_head: units are (layer, head_idx), t-test on mean head activation.
    For others:    units are (layer, neuron_idx), t-test on each dimension.

    Returns:
      - global_ranking: [(layer, unit_idx, t_value), ...] sorted desc
      - ablation_maps: {k%: {layer: [unit_indices]}}
      - control_means: {layer: np.ndarray} — mean control activation per layer
      - total_units: int
    """
    if top_k_percents is None:
        top_k_percents = [1.0, 5.0, 10.0]

    is_head = (component_name == "attn_head")
    layers = sorted(target_acts.keys())

    all_t_tuples = []
    control_means = {}
    per_layer_stats = {}

    for layer in layers:
        T = target_acts[layer]   # (N, D) or (N, n_heads, head_dim)
        C = control_acts[layer]

        # Store control means for mean-control ablation
        control_means[layer] = C.mean(axis=0)  # (D,) or (n_heads, head_dim)

        if is_head:
            # Per-head: compute t-test on each dim within the head,
            # then use L2 norm of t-values as head-level selectivity score.
            # This avoids the scalar-mean approach that causes inf when
            # mean activation has near-zero variance across samples.
            n_heads = T.shape[1]
            head_dim = T.shape[2]
            layer_max_t = 0.0
            for h in range(n_heads):
                t_per_dim = np.zeros(head_dim)
                for d in range(head_dim):
                    td = T[:, h, d]
                    cd = C[:, h, d]
                    if td.std() < 1e-10 and cd.std() < 1e-10:
                        continue
                    t_val, _ = ttest_ind(td, cd, equal_var=False)
                    t_per_dim[d] = t_val
                t_per_dim = np.nan_to_num(t_per_dim, nan=0.0,
                                          posinf=0.0, neginf=0.0)
                # Head selectivity = L2 norm of per-dim t-values
                head_score = float(np.linalg.norm(t_per_dim))
                all_t_tuples.append((layer, h, head_score))
                layer_max_t = max(layer_max_t, head_score)

            per_layer_stats[layer] = {
                "n_units": n_heads,
                "max_t": layer_max_t,
            }
        else:
            D = T.shape[1]
            t_vals = np.zeros(D)
            for d in range(D):
                if T[:, d].std() < 1e-10 and C[:, d].std() < 1e-10:
                    continue
                t_val, _ = ttest_ind(T[:, d], C[:, d], equal_var=False)
                t_vals[d] = t_val
            t_vals = np.nan_to_num(t_vals, nan=0.0, posinf=0.0, neginf=0.0)
            abs_t = np.abs(t_vals)  # # [FIX-ABS-T 2025-04]

            for d in range(D):
                all_t_tuples.append((layer, d, float(abs_t[d])))

            top_n = max(1, int(D * 0.01))
            per_layer_stats[layer] = {
                "n_units": D,
                "mean_top1pct_abs": float(np.mean(np.sort(abs_t)[-top_n:])),
                "max_abs_t": float(abs_t.max()),
            }

    # Sort globally by |t| (descending) — # [FIX-ABS-T 2025-04]
    all_t_tuples.sort(key=lambda x: x[2], reverse=True)

    # Total units
    if is_head:
        total_units = len(layers) * target_acts[layers[0]].shape[1]
    else:
        total_units = len(layers) * target_acts[layers[0]].shape[1]

    # Build ablation maps at each k%
    ablation_maps = {}
    for kp in top_k_percents:
        n_select = max(1, int(total_units * kp / 100))
        selected = all_t_tuples[:n_select]
        abl_map = {}
        for layer, unit, _ in selected:
            abl_map.setdefault(layer, []).append(unit)
        ablation_maps[kp] = abl_map

        n_layers_used = len(abl_map)
        min_t = selected[-1][2] if selected else 0
        print(f"      k={kp}%: {n_select} units across {n_layers_used} layers, "
              f"min_t={min_t:.2f}")

    return {
        "global_ranking": [(int(l), int(u), float(t))
                          for l, u, t in all_t_tuples[:5000]],
        "ablation_maps": {kp: {int(l): [int(x) for x in us]
                               for l, us in am.items()}
                         for kp, am in ablation_maps.items()},
        "control_means": {int(l): cm.tolist() for l, cm in control_means.items()},
        "per_layer_stats": {int(l): s for l, s in per_layer_stats.items()},
        "total_units": total_units,
    }


def run_localization(model, tokenizer, localizer_texts, top_k_percents=None,
                     batch_size=8):
    """
    Run global localization for all 4 components × all 4 domains.

    Returns: {domain: {component: localization_result}}
    """
    if top_k_percents is None:
        top_k_percents = [1.0, 5.0, 10.0]

    print("\n" + "=" * 70)
    print("MULTI-COMPONENT GLOBAL LOCALIZATION")
    print("=" * 70)

    all_loc = {}

    for cat in DOMAINS:
        if cat not in localizer_texts:
            continue

        target_texts = localizer_texts[cat]["target"]
        control_texts = localizer_texts[cat]["control"]
        if not target_texts or not control_texts:
            continue

        print(f"\n  [{cat.upper()}] Extracting all components...")
        print(f"    target: {len(target_texts)}, control: {len(control_texts)}")

        target_acts = extract_all_components(
            model, tokenizer, target_texts, batch_size=batch_size)
        control_acts = extract_all_components(
            model, tokenizer, control_texts, batch_size=batch_size)

        cat_loc = {}
        for comp in COMPONENTS:
            print(f"\n    Localizing {comp}...")
            cat_loc[comp] = localize_component(
                target_acts[comp], control_acts[comp], comp,
                top_k_percents=top_k_percents)

        all_loc[cat] = cat_loc

        del target_acts, control_acts
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return all_loc


# =====================================================================
# 3. Ablation Hooks (mean-control, per component)
# =====================================================================

class ComponentAblationHook:
    """Unified ablation hook for any component. Uses mean-control (not zero)."""

    def __init__(self, model):
        self.model = model
        self.handles = []

    def attach(self, component, ablation_map, control_means):
        """
        component: one of COMPONENTS
        ablation_map: {layer: [unit_indices]}
        control_means: {layer: list/ndarray} — control mean per layer
        """
        self.detach()

        for layer_idx, units in ablation_map.items():
            if not units:
                continue

            layer_module = self.model.model.layers[layer_idx]
            unit_indices = torch.tensor(units, dtype=torch.long)

            # Get control mean for this layer
            cm = control_means.get(layer_idx) or control_means.get(str(layer_idx))
            if cm is None:
                continue
            cm_tensor = torch.tensor(cm, dtype=torch.float32) if not isinstance(cm, torch.Tensor) else cm

            if component == "hidden_state":
                # Hook on decoder layer output
                def make_hook(idx, cm_vals):
                    def hook_fn(module, inp, output):
                        hs = output[0] if isinstance(output, tuple) else output
                        device = hs.device
                        hs = hs.clone()
                        hs[:, :, idx.to(device)] = cm_vals[idx].to(device).to(hs.dtype)
                        if isinstance(output, tuple):
                            return (hs,) + output[1:]
                        return hs
                    return hook_fn
                h = layer_module.register_forward_hook(
                    make_hook(unit_indices, cm_tensor))

            elif component == "attn_head":
                # Pre-hook on o_proj: input is (B, S, n_heads*head_dim)
                num_heads = self.model.config.num_attention_heads
                head_dim = self.model.config.hidden_size // num_heads

                def make_hook(head_idx, cm_vals, nh, hd):
                    def hook_fn(module, inp):
                        x = inp[0]  # (B, S, n_heads*head_dim)
                        device = x.device
                        B, S, _ = x.shape
                        x = x.clone().view(B, S, nh, hd)
                        # cm_vals shape: (n_heads, head_dim)
                        for hi in head_idx:
                            hi = int(hi)
                            x[:, :, hi, :] = cm_vals[hi].to(device).to(x.dtype)
                        x = x.view(B, S, nh * hd)
                        return (x,) + inp[1:]
                    return hook_fn
                h = layer_module.self_attn.o_proj.register_forward_pre_hook(
                    make_hook(unit_indices, cm_tensor, num_heads, head_dim))

            elif component == "gate":
                # Forward hook on gate_proj: modify output
                def make_hook(idx, cm_vals):
                    def hook_fn(module, inp, output):
                        device = output.device
                        output = output.clone()
                        output[:, :, idx.to(device)] = cm_vals[idx].to(device).to(output.dtype)
                        return output
                    return hook_fn
                h = layer_module.mlp.gate_proj.register_forward_hook(
                    make_hook(unit_indices, cm_tensor))

            elif component == "mlp_intermediate":
                # Pre-hook on down_proj: modify input
                def make_hook(idx, cm_vals):
                    def hook_fn(module, inp):
                        x = inp[0]
                        device = x.device
                        x = x.clone()
                        x[:, :, idx.to(device)] = cm_vals[idx].to(device).to(x.dtype)
                        return (x,) + inp[1:]
                    return hook_fn
                h = layer_module.mlp.down_proj.register_forward_pre_hook(
                    make_hook(unit_indices, cm_tensor))
            else:
                raise ValueError(f"Unknown component: {component}")

            self.handles.append(h)

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []


# =====================================================================
# 4. Task-Specific Evaluation (reused from v3)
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
            for d in DOMAINS}


# =====================================================================
# 5. Evaluation Data Loaders (reused from v3)
# =====================================================================

def load_all_eval_data(config, max_per_domain=500, seed=42):
    from datasets import load_dataset
    import random
    random.seed(seed)
    eval_data = {}

    # Language: BLiMP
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
        stimuli_dir = config["data"]["language"].get(
            "alkhamissi_stimuli_path", "data/stimuli/language/")
        items = []
        sentences, nonwords = [], []
        for csv_path in sorted(glob.glob(
                os.path.join(stimuli_dir, "langloc_fmri_*.csv"))):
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
        print(f"    {len(eval_data['language'])} langloc pairs (fallback)")

    # Reasoning: ARC-Challenge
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

    # Emotion: GoEmotions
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

    # ToM: ExploreToM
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
# 6. Ablation Sweep
# =====================================================================

def make_random_ablation_map(component, total_units_per_layer, n_layers,
                             n_select, n_layers_used, rng):
    """Generate random ablation map with same structure as specific map."""
    rand_layers = rng.choice(n_layers, min(n_layers_used, n_layers),
                             replace=False)
    rand_map = {}
    remaining = n_select
    per_layer = n_select // len(rand_layers)

    for i, rl in enumerate(rand_layers):
        n_this = per_layer if i < len(rand_layers) - 1 else remaining
        remaining -= per_layer
        n_this = min(n_this, total_units_per_layer)
        rand_map[int(rl)] = rng.choice(
            total_units_per_layer, n_this, replace=False).tolist()

    return rand_map


def run_ablation_sweep(model, tokenizer, all_loc, eval_data,
                       k_percents=None, n_random=5, seed=42):
    """
    For each component × each domain × each k%:
      - Specific ablation (mean-control) → eval all 4 domains
      - Random ablation (mean-control) → eval all 4 domains
    """
    rng = np.random.RandomState(seed)

    if k_percents is None:
        k_percents = [1.0, 5.0, 10.0]

    print("\n" + "=" * 70)
    print("MULTI-COMPONENT ABLATION SWEEP (mean-control)")
    print("=" * 70)

    # Baseline
    print("\n  Computing baseline...")
    t0 = time.time()
    baseline = evaluate_all_domains(model, tokenizer, eval_data)
    t_base = time.time() - t0
    print(f"  Baseline ({t_base:.0f}s):")
    for d in DOMAINS:
        print(f"    {d}: {baseline[d]:.4f}")

    n_evals = (len(COMPONENTS) * len(DOMAINS) * len(k_percents)
               * (1 + n_random))
    est_hours = n_evals * t_base / 3600
    print(f"\n  Total evals: {n_evals}, est: ~{est_hours:.1f} hours")

    all_results = {
        "baseline": baseline,
        "k_percents": k_percents,
        "n_random": n_random,
        "components": COMPONENTS,
    }

    for comp in COMPONENTS:
        print(f"\n{'=' * 70}")
        print(f"  COMPONENT: {comp.upper()}")
        print(f"{'=' * 70}")

        comp_results = {}

        for ablate_domain in DOMAINS:
            if (ablate_domain not in all_loc or
                    comp not in all_loc[ablate_domain]):
                print(f"\n  [SKIP] {ablate_domain}/{comp}")
                continue

            loc = all_loc[ablate_domain][comp]
            abl_maps = loc["ablation_maps"]
            control_means = loc["control_means"]
            total_units = loc["total_units"]

            # Determine units-per-layer for random baselines
            first_layer = min(int(k) for k in control_means.keys())
            cm_first = control_means[first_layer]
            if isinstance(cm_first, list):
                if comp == "attn_head":
                    units_per_layer = len(cm_first)  # n_heads
                else:
                    units_per_layer = len(cm_first)
            else:
                units_per_layer = len(cm_first)

            n_layers = model.config.num_hidden_layers

            domain_results = {}

            for kp in k_percents:
                kp_key = str(kp)
                if kp in abl_maps:
                    specific_map = abl_maps[kp]
                elif kp_key in abl_maps:
                    specific_map = abl_maps[kp_key]
                else:
                    # Build from ranking
                    ranking = loc["global_ranking"]
                    n_sel = max(1, int(total_units * kp / 100))
                    specific_map = {}
                    for layer, unit, _ in ranking[:n_sel]:
                        specific_map.setdefault(layer, []).append(unit)

                n_layers_used = len(specific_map)
                actual_n = sum(len(v) for v in specific_map.values())

                print(f"\n  {ablate_domain}/{comp} k={kp}% "
                      f"({actual_n} units, {n_layers_used} layers)")

                # Specific ablation
                hook = ComponentAblationHook(model)
                hook.attach(comp, specific_map, control_means)
                specific_acc = evaluate_all_domains(model, tokenizer, eval_data)
                hook.detach()

                # Random ablation
                random_accs = []
                for r in range(n_random):
                    rand_map = make_random_ablation_map(
                        comp, units_per_layer, n_layers,
                        actual_n, n_layers_used, rng)
                    hook_r = ComponentAblationHook(model)
                    hook_r.attach(comp, rand_map, control_means)
                    rand_acc = evaluate_all_domains(model, tokenizer, eval_data)
                    hook_r.detach()
                    random_accs.append(rand_acc)

                random_mean = {d: float(np.mean([r[d] for r in random_accs]))
                              for d in DOMAINS}
                random_std = {d: float(np.std([r[d] for r in random_accs]))
                             for d in DOMAINS}

                # Print results
                print(f"  {'':>12s} | {'base':>7s} {'spec':>7s} "
                      f"{'rand':>7s} {'Δspec':>7s} {'Δrand':>7s} {'sel?':>5s}")
                print(f"  {'-'*12}-+-{'-'*48}")
                for ed in DOMAINS:
                    bl = baseline[ed]
                    sp = specific_acc[ed]
                    rm = random_mean[ed]
                    ds = sp - bl
                    dr = rm - bl
                    sel = "YES" if ds < dr - 0.005 else "no"
                    mk = " <--" if ed == ablate_domain else ""
                    print(f"  {ed:>12s} | {bl:7.4f} {sp:7.4f} "
                          f"{rm:7.4f} {ds:+7.4f} {dr:+7.4f} {sel:>5s}{mk}")

                domain_results[f"k_{kp}"] = {
                    "k_percent": kp,
                    "n_units": actual_n,
                    "n_layers": n_layers_used,
                    "specific": specific_acc,
                    "random_mean": random_mean,
                    "random_std": random_std,
                    "random_all": random_accs,
                }

            comp_results[ablate_domain] = domain_results

        all_results[comp] = comp_results

    # ---- Summary matrices ----
    print_summary(all_results, baseline)

    return all_results


def print_summary(all_results, baseline):
    """Print cross-component summary tables."""
    print("\n" + "=" * 70)
    print("CROSS-COMPONENT SUMMARY")
    print("=" * 70)

    k_percents = all_results.get("k_percents", [1.0, 5.0, 10.0])

    for kp in k_percents:
        key = f"k_{kp}"
        print(f"\n  === k={kp}% ===")

        for comp in COMPONENTS:
            if comp not in all_results:
                continue
            comp_data = all_results[comp]

            print(f"\n  {comp} — Selectivity (Δ_specific - Δ_random on diagonal):")
            print(f"  {'ablate↓':>12s} |" +
                  "".join(f" {d[:8]:>8s}" for d in DOMAINS) +
                  " | sel_ratio")
            print(f"  {'-'*12}-+-{'-'*40}-+-{'-'*10}")

            for ad in DOMAINS:
                if ad not in comp_data or key not in comp_data[ad]:
                    continue
                row = comp_data[ad][key]
                row_str = f"  {ad:>12s} |"
                diag_spec = diag_rand = None
                for ed in DOMAINS:
                    drop = row["specific"].get(ed, baseline[ed]) - baseline[ed]
                    row_str += f" {drop:+8.4f}"
                    if ed == ad:
                        diag_spec = drop
                        diag_rand = (row["random_mean"].get(ed, baseline[ed])
                                    - baseline[ed])
                if diag_spec is not None and diag_rand is not None:
                    ratio = (diag_spec / diag_rand
                             if abs(diag_rand) > 0.001 else float('inf'))
                    row_str += f" | {ratio:8.2f}x"
                print(row_str)


# =====================================================================
# 7. Utilities
# =====================================================================

def save_results(results, path):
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
        if isinstance(obj, (tuple, set)):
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


# =====================================================================
# 8. Main
# =====================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Causal Validation v4: Multi-Component Mean-Control Ablation")
    parser.add_argument("--model-name", type=str,
                       default="meta-llama/Llama-3.1-8B")
    parser.add_argument("--results-dir", type=str, required=True)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=500)
    parser.add_argument("--n-random", type=int, default=5)
    parser.add_argument("--k-percents", type=str, default="1.0,5.0,10.0",
                       help="Comma-separated k%% values for ablation sweep")
    parser.add_argument("--random-init", action="store_true")
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--skip-localization", action="store_true",
                       help="Load localization from previous run")
    parser.add_argument("--skip-sweep", action="store_true",
                       help="Only run localization, skip ablation sweep")
    parser.add_argument("--components", type=str, default=None,
                       help="Comma-separated component names to run "
                            "(default: all)")
    args = parser.parse_args()

    import yaml
    if args.config:
        with open(args.config) as f:
            config = yaml.safe_load(f)
    else:
        config = {
            "data": {"language": {
                "alkhamissi_stimuli_path": "data/stimuli/language/"}},
            "prompts": {"language": 'Read: "{text}"',
                       "emotion": 'Read: "{text}"'},
        }

    k_percents = [float(x) for x in args.k_percents.split(",")]

    if args.components:
        components_to_run = [c.strip() for c in args.components.split(",")]
        global COMPONENTS
        COMPONENTS = [c for c in COMPONENTS if c in components_to_run]

    results_dir = os.path.join(args.results_dir, "causal_v4")
    os.makedirs(results_dir, exist_ok=True)

    print("=" * 70)
    print("D3 CAUSAL VALIDATION v4")
    print("  Multi-Component Mean-Control Ablation")
    print(f"  Components: {COMPONENTS}")
    print(f"  k%%: {k_percents}")
    print("=" * 70)

    # Load model
    print("\n  Loading model...")
    from extraction.hidden_states import load_model_and_tokenizer
    model, tokenizer = load_model_and_tokenizer(
        args.model_name, dtype=args.dtype, random_init=args.random_init)

    # Load eval data
    print("\n  Loading evaluation data...")
    eval_data = load_all_eval_data(config, max_per_domain=args.max_eval_samples)

    # ---- Localization ----
    loc_path = os.path.join(results_dir, "localization.json")
    all_loc = None

    if not args.skip_localization:
        print("\n  Loading localizer data...")
        from data.loaders import load_all_localizer_data
        loc_data = load_all_localizer_data(config, debug=False)
        localizer_texts = {}
        for cat in DOMAINS:
            if cat in loc_data:
                t_samples, c_samples = loc_data[cat]
                localizer_texts[cat] = {
                    "target": [s["text"] for s in t_samples],
                    "control": [s["text"] for s in c_samples],
                }
                print(f"    {cat}: {len(t_samples)} target, "
                      f"{len(c_samples)} control")

        all_loc = run_localization(
            model, tokenizer, localizer_texts,
            top_k_percents=k_percents, batch_size=args.batch_size)

        # Save (without huge control_means to keep file size reasonable)
        loc_save = {}
        for cat in all_loc:
            loc_save[cat] = {}
            for comp in all_loc[cat]:
                loc_save[cat][comp] = {
                    k: v for k, v in all_loc[cat][comp].items()
                    if k != "control_means"
                }
        save_results(loc_save, loc_path)

        # Save control means separately (they can be large)
        cm_path = os.path.join(results_dir, "control_means.json")
        cm_save = {}
        for cat in all_loc:
            cm_save[cat] = {}
            for comp in all_loc[cat]:
                cm_save[cat][comp] = all_loc[cat][comp].get("control_means", {})
        save_results(cm_save, cm_path)

    if all_loc is None:
        # Try loading from disk
        if os.path.exists(loc_path):
            print(f"\n  Loading localization from {loc_path}...")
            with open(loc_path) as f:
                all_loc = json.load(f)
            # Load control means
            cm_path = os.path.join(results_dir, "control_means.json")
            if os.path.exists(cm_path):
                with open(cm_path) as f:
                    cm_data = json.load(f)
                for cat in all_loc:
                    for comp in all_loc[cat]:
                        if cat in cm_data and comp in cm_data[cat]:
                            all_loc[cat][comp]["control_means"] = \
                                cm_data[cat][comp]
            # Fix key types
            for cat in all_loc:
                for comp in all_loc[cat]:
                    if "ablation_maps" in all_loc[cat][comp]:
                        all_loc[cat][comp]["ablation_maps"] = {
                            float(k): {int(l): v for l, v in am.items()}
                            for k, am in
                            all_loc[cat][comp]["ablation_maps"].items()
                        }
                    if "control_means" in all_loc[cat][comp]:
                        all_loc[cat][comp]["control_means"] = {
                            int(k): v for k, v in
                            all_loc[cat][comp]["control_means"].items()
                        }
        else:
            print("  [ERROR] No localization data found. "
                  "Run without --skip-localization first.")
            return

    # ---- Ablation sweep ----
    if not args.skip_sweep and all_loc:
        sweep_results = run_ablation_sweep(
            model, tokenizer, all_loc, eval_data,
            k_percents=k_percents, n_random=args.n_random)
        save_results(sweep_results,
                    os.path.join(results_dir, "ablation_sweep.json"))

    print("\n" + "=" * 70)
    print("CAUSAL VALIDATION v4 COMPLETE")
    print(f"  Results: {results_dir}")
    print("=" * 70)

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()