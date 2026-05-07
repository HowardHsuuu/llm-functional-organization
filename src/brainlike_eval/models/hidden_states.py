from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from brainlike_eval.data.schemas import Sample
from brainlike_eval.io import ensure_dir, save_json


def load_model_and_tokenizer(
    model_name: str,
    dtype: str = "float16",
    device: str = "auto",
    random_init: bool = False,
    output_hidden_states: bool = True,
):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    torch_dtype = torch.float16 if dtype == "float16" else torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if random_init:
        config = AutoConfig.from_pretrained(model_name)
        config.output_hidden_states = output_hidden_states
        target_device = "cuda" if torch.cuda.is_available() else "cpu"
        model = AutoModelForCausalLM.from_config(config).to(torch_dtype).to(target_device)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map=device,
            output_hidden_states=output_hidden_states,
        )
    model.eval()
    return model, tokenizer


def extract_batch(
    model,
    tokenizer,
    texts: list[str],
    max_seq_length: int = 512,
    *,
    pooling: str = "last_token",
) -> np.ndarray:
    inputs = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_seq_length,
    )
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    hidden_states = outputs.hidden_states[1:]
    batch = len(texts)
    layers = len(hidden_states)
    width = hidden_states[0].shape[-1]
    out = np.empty((batch, layers, width), dtype=np.float32)
    if pooling == "mean":
        mask = inputs["attention_mask"].unsqueeze(-1).float()
        for layer_idx, hs in enumerate(hidden_states):
            summed = (hs * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1)
            out[:, layer_idx] = (summed / counts).float().cpu().numpy()
    elif pooling == "last_token":
        last_positions = inputs["attention_mask"].sum(dim=1) - 1
        for layer_idx, hs in enumerate(hidden_states):
            for row_idx in range(batch):
                out[row_idx, layer_idx] = hs[row_idx, last_positions[row_idx]].float().cpu().numpy()
    else:
        raise ValueError(f"Unknown pooling mode: {pooling}")
    return out


def extract_dataset(
    model,
    tokenizer,
    samples: list[Sample],
    output_dir: str | Path,
    name: str,
    batch_size: int,
    max_seq_length: int,
    pooling: str = "last_token",
) -> np.ndarray:
    output_dir = ensure_dir(output_dir)
    batches = []
    texts = [sample.text for sample in samples]
    for start in range(0, len(texts), batch_size):
        batches.append(extract_batch(
            model,
            tokenizer,
            texts[start:start + batch_size],
            max_seq_length,
            pooling=pooling,
        ))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    hidden_states = np.concatenate(batches, axis=0) if batches else np.empty((0, 0, 0))
    np.save(output_dir / f"{name}_hidden_states.npy", hidden_states)
    save_json(
        [{"text": sample.text, **sample.meta} for sample in samples],
        output_dir / f"{name}_metadata.json",
    )
    gc.collect()
    return hidden_states


def load_hidden_states(output_dir: str | Path, name: str) -> tuple[np.ndarray, list[dict]]:
    output_dir = Path(output_dir)
    hidden_states = np.load(output_dir / f"{name}_hidden_states.npy")
    metadata_path = output_dir / f"{name}_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else []
    return hidden_states, metadata


def load_named_arrays(output_dir: str | Path, names: Iterable[str]) -> dict[str, np.ndarray]:
    out = {}
    for name in names:
        path = Path(output_dir) / f"{name}_hidden_states.npy"
        if path.exists():
            out[name] = np.load(path)
    return out
