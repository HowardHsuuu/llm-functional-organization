"""Model-facing helpers shared by localization and held-out scoring."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F

from .localization import Moments
from .sites import hooks

Corpora = Mapping[str, Sequence[str]]


def check_names(mapping: Mapping, label: str) -> None:
    if not isinstance(mapping, Mapping) or not mapping:
        raise ValueError(f"{label} must be a nonempty mapping")
    if any(not isinstance(key, str) or not key.strip() for key in mapping):
        raise ValueError(f"{label} names must be nonempty strings")


def encode(
    tokenizer, groups: Corpora, *, batch_size: int, max_length: int, held_out: bool
) -> dict[str, list[list[int]]]:
    check_names(groups, "corpora")
    encoded = {}
    for name, texts in groups.items():
        if isinstance(texts, str) or not isinstance(texts, Sequence) or not texts:
            raise ValueError(f"{name!r} must contain a nonempty sequence of texts")
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError(f"{name!r} contains a blank or invalid text")
        rows = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            ids = tokenizer(batch, padding=False, truncation=False, add_special_tokens=False)[
                "input_ids"
            ]
            if len(ids) != len(batch):
                raise ValueError("Tokenizer must return one token sequence per input")
            for row in ids:
                minimum = 2 if held_out else 1
                if not minimum <= len(row) <= max_length:
                    raise ValueError(
                        f"{name!r} row {len(rows)} has {len(row)} tokens. "
                        f"Expected {minimum} to {max_length} tokens."
                    )
                rows.append(list(row))
        encoded[name] = rows
    return encoded


def batches(model, tokenizer, rows, batch_size):
    device = model.get_input_embeddings().weight.device
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", None) or 0
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        length = max(map(len, batch))
        ids = torch.tensor([row + [pad_id] * (length - len(row)) for row in batch], device=device)
        lengths = torch.tensor([len(row) for row in batch], device=device)
        mask = torch.arange(length, device=device)[None, :] < lengths[:, None]
        yield ids, mask.long()


@contextmanager
def inference(model):
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad():
            yield
    finally:
        for module, training in modes:
            module.training = training


def activations(model, tokenizer, rows, batch_size, site, pooling):
    """Yield pooled readouts and the corresponding values at the intervention sites."""
    # Hugging Face exposes the decoder separately. Avoid allocating vocabulary
    # logits for every position when we only need intermediate activations.
    if pooling not in ("mean", "last_token", "hidden_last_token"):
        raise ValueError("Choose mean, last_token or hidden_last_token pooling")
    hidden_states = pooling == "hidden_last_token"
    if hidden_states and site != "residual":
        raise ValueError("hidden_last_token requires site='residual'")
    decoder = getattr(model, "base_model", model)
    pooled = {}

    def endpoint(x):
        last = mask.sum(1).to(x.device) - 1
        return x[torch.arange(len(x), device=x.device), last].float()

    def capture(index, hidden):
        if index in pooled or hidden.ndim != 3 or hidden.shape[:2] != mask.shape:
            raise ValueError("Expected each block to emit [batch, tokens, width] exactly once")
        if pooling != "mean":
            pooled[index] = endpoint(hidden)
            return
        weights = mask.to(hidden.device, dtype=torch.float32)
        weights = weights / weights.sum(dim=1, keepdim=True)
        pooled[index] = (hidden.float() * weights.unsqueeze(-1)).sum(dim=1)

    with hooks(model, site, capture) as n_layers:
        for ids, mask in batches(model, tokenizer, rows, batch_size):
            pooled.clear()
            options = {"output_hidden_states": True, "return_dict": True} if hidden_states else {}
            output = decoder(input_ids=ids, attention_mask=mask, use_cache=False, **options)
            if len(pooled) != n_layers:
                raise ValueError("The model did not run every transformer block")
            sites = torch.stack([pooled[i].cpu() for i in range(n_layers)], dim=1).numpy()
            # HF may expose a normalized final state. Rank those readouts when requested,
            # but calibrate edits on the block outputs captured in the same forward pass.
            values = sites
            if hidden_states:
                states = [endpoint(x).cpu() for x in output.hidden_states[1:]]
                values = torch.stack(states, dim=1).numpy()
                if values.shape != sites.shape or not np.isfinite(values).all():
                    raise ValueError("Expected one finite hidden state per block")
            del output
            if not np.isfinite(sites).all():
                raise ValueError("Non-finite model activations during localization")
            yield values, sites


def collect(model, tokenizer, rows, batch_size, site, pooling="mean") -> Moments:
    moments = None
    for values, sites in activations(model, tokenizer, rows, batch_size, site, pooling):
        batch = Moments.batch(values, sites)
        moments = batch if moments is None else moments.merge(batch)
    return moments


def mean_logprob(model, tokenizer, rows, batch_size) -> float:
    """Token-weighted next-token log probability in nats, excluding padding."""
    nll = 0.0
    count = 0
    for ids, mask in batches(model, tokenizer, rows, batch_size):
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False, return_dict=True).logits
        targets = ids[:, 1:].masked_fill(mask[:, 1:] == 0, -100).to(logits.device)
        # Limit float32 workspace when the vocabulary is large.
        loss = logits.new_zeros((), dtype=torch.float32)
        for start in range(0, targets.size(1), 64):
            labels = targets[:, start : start + 64]
            chunk = logits[:, start : start + labels.size(1)]
            loss += F.cross_entropy(
                chunk.reshape(-1, chunk.size(-1)).float(), labels.reshape(-1), reduction="sum"
            )
        nll += loss.item()
        count += int(mask[:, 1:].sum().item())
        del chunk
        del logits
    return -nll / count
