from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from brainlike_eval.data.schemas import Sample
from brainlike_eval.io import ensure_dir, save_json


class TextProcessorAdapter:
    """Expose a processor-backed text tokenizer interface for text-only runs."""

    def __init__(self, processor):
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", None)
        if self.tokenizer is None:
            raise ValueError("AutoProcessor must expose a tokenizer for text-only evaluation.")

    def __call__(self, *args, **kwargs):
        if "text" in kwargs:
            return self.processor(**kwargs)
        if args:
            return self.processor(text=args[0], **kwargs)
        return self.processor(**kwargs)

    def decode(self, *args, **kwargs):
        decoder = getattr(self.processor, "decode", None)
        if decoder is not None:
            return decoder(*args, **kwargs)
        return self.tokenizer.decode(*args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self.tokenizer, name)

    @property
    def pad_token(self):
        return self.tokenizer.pad_token

    @pad_token.setter
    def pad_token(self, value):
        self.tokenizer.pad_token = value

    @property
    def eos_token(self):
        return self.tokenizer.eos_token

    @property
    def pad_token_id(self):
        return self.tokenizer.pad_token_id

    @property
    def eos_token_id(self):
        return self.tokenizer.eos_token_id


def load_model_and_tokenizer(
    model_name: str,
    dtype: str = "float16",
    device: str = "auto",
    random_init: bool = False,
    output_hidden_states: bool = True,
    loader: str | None = None,
    attn_implementation: str | None = None,
):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    torch_dtype = torch.float16 if dtype == "float16" else torch.bfloat16
    loader = loader or infer_model_loader(model_name)

    if loader in {"causal_lm", "auto_causal_lm"}:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model_cls = AutoModelForCausalLM
    elif loader in {"image_text_to_text", "auto_image_text_to_text"}:
        import transformers

        model_cls = getattr(transformers, "AutoModelForImageTextToText", None)
        processor_cls = getattr(transformers, "AutoProcessor", None)
        if model_cls is None or processor_cls is None:
            raise ImportError(
                "Gemma 4 configs require the official Transformers image-text-to-text "
                "loader. Please upgrade Transformers in the run environment "
                "(for example: pip install -U transformers torch accelerate)."
            )

        processor = processor_cls.from_pretrained(model_name)
        tokenizer = TextProcessorAdapter(processor)
    else:
        raise ValueError(f"Unsupported model loader {loader!r} for {model_name!r}.")

    _ensure_pad_token(tokenizer)
    if random_init:
        config = AutoConfig.from_pretrained(model_name)
        config.output_hidden_states = output_hidden_states
        target_device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model_cls.from_config(config).to(torch_dtype).to(target_device)
    else:
        model = model_cls.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map=device,
            output_hidden_states=output_hidden_states,
            **({"attn_implementation": attn_implementation} if attn_implementation else {}),
        )
    model.eval()
    return model, tokenizer


def infer_model_loader(model_name: str) -> str:
    slug = model_name.lower().split("/")[-1]
    if slug.startswith("gemma-4-"):
        return "image_text_to_text"
    return "causal_lm"


def _ensure_pad_token(tokenizer) -> None:
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token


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
