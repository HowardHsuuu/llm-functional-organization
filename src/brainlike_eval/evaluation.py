from __future__ import annotations

from typing import Iterable

import numpy as np
import torch

from brainlike_eval.data.loaders import CATEGORIES, load_analysis_sets


def texts_from_config(config: dict, *, debug: bool = False, max_per_domain: int | None = None) -> dict[str, list[str]]:
    analysis_sets = load_analysis_sets(config, debug=debug)
    out = {}
    for domain in CATEGORIES:
        samples = analysis_sets.get(domain, [])
        texts = [sample.text for sample in samples]
        out[domain] = texts[:max_per_domain] if max_per_domain else texts
    return out


def average_loss(
    model,
    tokenizer,
    texts: Iterable[str],
    *,
    max_length: int = 512,
    batch_size: int = 4,
) -> float:
    texts = list(texts)
    if not texts:
        return 0.0
    device = next(model.parameters()).device
    total_loss = 0.0
    total_tokens = 0
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}
        labels = inputs["input_ids"].clone()
        labels[inputs["attention_mask"] == 0] = -100
        with torch.no_grad():
            outputs = model(**inputs, labels=labels)
        n_tokens = int(inputs["attention_mask"].sum().item())
        total_loss += float(outputs.loss.detach().cpu()) * n_tokens
        total_tokens += n_tokens
    return float(total_loss / max(1, total_tokens))


def evaluate_losses(
    model,
    tokenizer,
    eval_texts: dict[str, list[str]],
    *,
    domains: list[str] | None = None,
    max_length: int = 512,
    batch_size: int = 4,
) -> dict[str, dict[str, float]]:
    domains = domains or list(eval_texts)
    return {
        domain: {
            "loss": average_loss(
                model,
                tokenizer,
                eval_texts.get(domain, []),
                max_length=max_length,
                batch_size=batch_size,
            )
        }
        for domain in domains
        if eval_texts.get(domain)
    }


def one_vs_rest_probe_data(
    analysis_hs: dict[str, np.ndarray],
    target_domain: str,
    *,
    layer: int = -1,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    positive = analysis_hs[target_domain][:, layer, :]
    negatives = [hs[:, layer, :] for domain, hs in analysis_hs.items() if domain != target_domain]
    negative = np.concatenate(negatives, axis=0)
    n = min(len(positive), len(negative))
    positive = positive[rng.choice(len(positive), n, replace=False)]
    negative = negative[rng.choice(len(negative), n, replace=False)]
    x = np.concatenate([positive, negative], axis=0).astype(np.float64)
    y = np.array([1] * n + [0] * n, dtype=np.int64)
    order = rng.permutation(len(y))
    return x[order], y[order]
