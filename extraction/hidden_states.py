"""
Hidden state extraction from LLMs.

For each input sample, extracts last-token hidden states from ALL layers.
Output shape per sample: (num_layers, hidden_size)

Designed for Colab/cloud: processes in batches, saves to disk incrementally.

Key decisions (documented):
- Uses BASE model (not Instruct) to avoid RLHF-induced representation shifts
- Extracts residual stream (transformer block output), not MLP intermediate
- Last-token pooling (consistent with AlKhamissi et al. 2024)
- No chat template applied
"""

import os
import gc
import json
import torch
import numpy as np
from typing import List, Dict, Optional, Tuple
from pathlib import Path


def load_model_and_tokenizer(
    model_name: str,
    dtype: str = "float16",
    device: str = "auto",
    random_init: bool = False,
):
    """
    Load a base HuggingFace model with output_hidden_states enabled.

    Args:
        model_name: HuggingFace model identifier (e.g., "meta-llama/Llama-3.2-1B")
        dtype: "float16" or "bfloat16"
        device: "auto", "cuda", "cpu"
        random_init: If True, use random weights (same architecture)

    Returns:
        model, tokenizer
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

    torch_dtype = torch.float16 if dtype == "float16" else torch.bfloat16

    print(f"Loading model: {model_name}")
    print(f"  dtype: {dtype}, device: {device}, random_init: {random_init}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if random_init:
        config = AutoConfig.from_pretrained(model_name)
        config.output_hidden_states = True
        model = AutoModelForCausalLM.from_config(config).to(torch_dtype)
        if device == "auto":
            model = model.to("cpu")
        else:
            model = model.to(device)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map=device,
            output_hidden_states=True,
        )
    model.eval()

    # Report model info
    config = model.config
    num_layers = config.num_hidden_layers
    hidden_size = config.hidden_size
    print(f"  Loaded: {num_layers} layers, hidden_size={hidden_size}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

    return model, tokenizer


def extract_hidden_states_batch(
    model,
    tokenizer,
    texts: List[str],
    max_seq_length: int = 512,
) -> np.ndarray:
    """
    Extract last-token hidden states for a batch of texts.

    Args:
        model: HuggingFace CausalLM with output_hidden_states=True
        tokenizer: Corresponding tokenizer
        texts: List of input strings (already formatted with prompt template)
        max_seq_length: Maximum sequence length

    Returns:
        np.ndarray of shape (batch_size, num_layers, hidden_size)
        where num_layers = num_hidden_layers (excludes embedding layer)
    """
    # Tokenize without chat template (base model)
    inputs = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_seq_length,
    )

    # Move to model device
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)

    # outputs.hidden_states: tuple of (num_layers + 1) tensors
    # Index 0 = embedding output, Index 1..L = transformer block outputs
    # We want transformer block outputs only (layers 0 to L-1)
    hidden_states = outputs.hidden_states[1:]  # Skip embedding layer

    # For each sample, find the last non-padding token
    attention_mask = inputs["attention_mask"]  # (batch, seq_len)
    # Last real token index = sum of attention mask - 1
    seq_lengths = attention_mask.sum(dim=1) - 1  # (batch,)

    batch_size = len(texts)
    num_layers = len(hidden_states)
    hidden_size = hidden_states[0].shape[-1]

    result = np.zeros((batch_size, num_layers, hidden_size), dtype=np.float32)

    for layer_idx, layer_hs in enumerate(hidden_states):
        # layer_hs shape: (batch, seq_len, hidden_size)
        for batch_idx in range(batch_size):
            last_pos = seq_lengths[batch_idx].item()
            result[batch_idx, layer_idx] = (
                layer_hs[batch_idx, last_pos].float().cpu().numpy()
            )

    return result


def extract_and_save(
    model,
    tokenizer,
    samples: List[Dict],
    output_dir: str,
    category: str,
    batch_size: int = 8,
    max_seq_length: int = 512,
):
    """
    Extract hidden states for all samples in a category and save to disk.

    Saves incrementally to handle OOM / interruptions on Colab.

    Output files:
        {output_dir}/{category}_hidden_states.npy  — shape (N, num_layers, hidden_size)
        {output_dir}/{category}_metadata.json       — sample metadata

    Args:
        model: Loaded model
        tokenizer: Loaded tokenizer
        samples: List of sample dicts with "text" key
        output_dir: Directory to save outputs
        category: Category name for file naming
        batch_size: Inference batch size
        max_seq_length: Max sequence length
    """
    os.makedirs(output_dir, exist_ok=True)

    texts = [s["text"] for s in samples]
    n_samples = len(texts)
    n_batches = (n_samples + batch_size - 1) // batch_size

    all_hidden_states = []

    print(f"\n  Extracting {category}: {n_samples} samples, {n_batches} batches")

    for batch_idx in range(n_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, n_samples)
        batch_texts = texts[start:end]

        hs = extract_hidden_states_batch(
            model, tokenizer, batch_texts, max_seq_length
        )
        all_hidden_states.append(hs)

        if (batch_idx + 1) % 10 == 0 or batch_idx == n_batches - 1:
            print(f"    Batch {batch_idx + 1}/{n_batches} done")

        # Clear GPU cache periodically
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Concatenate all batches
    hidden_states = np.concatenate(all_hidden_states, axis=0)
    print(f"  Final shape: {hidden_states.shape}")
    # Expected: (N, num_layers, hidden_size)

    # Save
    hs_path = os.path.join(output_dir, f"{category}_hidden_states.npy")
    np.save(hs_path, hidden_states)
    print(f"  Saved hidden states: {hs_path} ({hidden_states.nbytes / 1e6:.1f} MB)")

    # Save metadata (everything except "text" to save space)
    meta = [s["meta"] for s in samples]
    meta_path = os.path.join(output_dir, f"{category}_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  Saved metadata: {meta_path}")

    # Free memory
    del all_hidden_states
    gc.collect()

    return hidden_states


def load_hidden_states(output_dir: str, category: str) -> Tuple[np.ndarray, List[Dict]]:
    """
    Load previously extracted hidden states from disk.

    Returns:
        hidden_states: np.ndarray of shape (N, num_layers, hidden_size)
        metadata: List of metadata dicts
    """
    hs_path = os.path.join(output_dir, f"{category}_hidden_states.npy")
    meta_path = os.path.join(output_dir, f"{category}_metadata.json")

    hidden_states = np.load(hs_path)
    with open(meta_path, "r") as f:
        metadata = json.load(f)

    print(f"Loaded {category}: shape={hidden_states.shape}")
    return hidden_states, metadata


def extract_all_categories(
    model,
    tokenizer,
    data,
    output_dir: str,
    batch_size: int = 8,
    max_seq_length: int = 512,
) -> Dict[str, np.ndarray]:
    """
    Extract hidden states for all categories (target + control).

    Args:
        data: Dict from load_all_data(), each value is (target_samples, control_samples)
    """
    results = {}
    categories = ["language", "reasoning", "emotion", "tom"]

    for cat in categories:
        if cat not in data:
            print(f"[SKIP] {cat} not in data")
            continue

        target_samples, control_samples = data[cat]

        results[f"{cat}_target"] = extract_and_save(
            model, tokenizer, target_samples,
            output_dir=output_dir,
            category=f"{cat}_target",
            batch_size=batch_size,
            max_seq_length=max_seq_length,
        )

        results[f"{cat}_control"] = extract_and_save(
            model, tokenizer, control_samples,
            output_dir=output_dir,
            category=f"{cat}_control",
            batch_size=batch_size,
            max_seq_length=max_seq_length,
        )

    return results


def load_all_hidden_states(output_dir: str) -> Dict[str, np.ndarray]:
    """Load all previously saved hidden states (target + control per category)."""
    categories = ["language", "reasoning", "emotion", "tom"]
    results = {}
    for cat in categories:
        for suffix in ["target", "control"]:
            key = f"{cat}_{suffix}"
            path = os.path.join(output_dir, f"{key}_hidden_states.npy")
            if os.path.exists(path):
                results[key], _ = load_hidden_states(output_dir, key)
    return results