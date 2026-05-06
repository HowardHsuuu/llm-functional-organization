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


def choice_log_likelihoods(
    model,
    tokenizer,
    prompts_and_choices: list[tuple[str, list[str]]],
    *,
    max_length: int = 512,
    batch_size: int = 16,
    normalize: str = "avg_logprob",
) -> list[list[dict[str, float | int | str]]]:
    """Score candidate answer suffixes under a causal LM.

    Each candidate is scored as the conditional log-likelihood of the answer text
    given the prompt. We refuse to truncate because truncation would silently
    change the question being evaluated.
    """
    if normalize not in {"avg_logprob", "sum_logprob"}:
        raise ValueError(f"Unsupported choice normalization: {normalize}")
    if not prompts_and_choices:
        return []
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id
    if pad_token_id is None:
        raise ValueError("Tokenizer must define pad_token_id or eos_token_id for forced-choice scoring.")

    device = next(model.parameters()).device
    flat: list[dict[str, object]] = []
    grouped: list[list[dict[str, float | int | str]]] = [[] for _ in prompts_and_choices]
    for example_idx, (prompt, choices) in enumerate(prompts_and_choices):
        if not choices:
            raise ValueError(f"Forced-choice example {example_idx} has no candidates.")
        prompt_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
        for choice_idx, choice in enumerate(choices):
            suffix = _answer_suffix(choice)
            full_ids = tokenizer(prompt + suffix, add_special_tokens=True)["input_ids"]
            if full_ids[:len(prompt_ids)] != prompt_ids:
                raise ValueError(
                    "Tokenizer prefix mismatch while scoring forced-choice answer. "
                    f"Example={example_idx}, choice={choice!r}. This would make candidate masking ambiguous."
                )
            if len(full_ids) == len(prompt_ids):
                raise ValueError(f"Choice {choice!r} produced zero answer tokens for example {example_idx}.")
            if len(full_ids) > max_length:
                raise ValueError(
                    f"Forced-choice sequence exceeds max_length={max_length}: "
                    f"example={example_idx}, choice={choice!r}, tokens={len(full_ids)}. "
                    "Increase --max-length/--max-seq-length rather than silently truncating."
                )
            flat.append(
                {
                    "example_idx": example_idx,
                    "choice_idx": choice_idx,
                    "choice": choice,
                    "input_ids": full_ids,
                    "prompt_len": len(prompt_ids),
                }
            )

    for start in range(0, len(flat), batch_size):
        batch = flat[start:start + batch_size]
        seq_len = max(len(row["input_ids"]) for row in batch)
        input_ids = torch.full((len(batch), seq_len), int(pad_token_id), dtype=torch.long, device=device)
        attention_mask = torch.zeros_like(input_ids)
        labels = torch.full_like(input_ids, -100)
        for row_idx, row in enumerate(batch):
            ids = torch.tensor(row["input_ids"], dtype=torch.long, device=device)
            length = ids.numel()
            prompt_len = int(row["prompt_len"])
            input_ids[row_idx, :length] = ids
            attention_mask[row_idx, :length] = 1
            labels[row_idx, prompt_len:length] = ids[prompt_len:length]
        with torch.no_grad():
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        log_probs = torch.log_softmax(logits[:, :-1, :].float(), dim=-1)
        shifted_labels = labels[:, 1:]
        mask = shifted_labels != -100
        safe_labels = shifted_labels.masked_fill(~mask, 0)
        token_log_probs = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
        token_log_probs = token_log_probs.masked_fill(~mask, 0.0)
        sums = token_log_probs.sum(dim=1).detach().cpu().numpy()
        counts = mask.sum(dim=1).detach().cpu().numpy()
        for row, score_sum, token_count in zip(batch, sums, counts):
            if int(token_count) <= 0:
                raise ValueError(f"No scored answer tokens for forced-choice row: {row['choice']!r}")
            score = float(score_sum if normalize == "sum_logprob" else score_sum / int(token_count))
            grouped[int(row["example_idx"])].append(
                {
                    "choice_index": int(row["choice_idx"]),
                    "choice": str(row["choice"]),
                    "score": score,
                    "sum_logprob": float(score_sum),
                    "avg_logprob": float(score_sum / int(token_count)),
                    "token_count": int(token_count),
                }
            )

    for choices in grouped:
        choices.sort(key=lambda row: int(row["choice_index"]))
    return grouped


def _answer_suffix(choice: str) -> str:
    choice = str(choice).strip()
    if not choice:
        raise ValueError("Forced-choice candidates must be non-empty strings.")
    return " " + choice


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
