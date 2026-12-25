"""Clean/corrupted prompts, answer margins and gradient-based localization."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from inspect import signature

import numpy as np
import torch

from ._inference import check_names
from .localization import Calibration, rank
from .sites import hooks


@dataclass(frozen=True)
class PromptPair:
    """The clean prompt favors answer. Omit foil to compare a shared continuation."""

    clean: str
    corrupted: str
    answer: str
    foil: str | None = None


Pairs = Mapping[str, Sequence[PromptPair]]


@dataclass(frozen=True)
class EncodedPair:
    clean: list[int]
    corrupted: list[int]
    answer: list[int]
    foil: list[int] | None


def fingerprint(row):
    return sha256(np.asarray(row, dtype="<i8").tobytes()).digest()


def encode_pairs(tokenizer, groups: Pairs, max_length: int, *, seen=None):
    check_names(groups, "paired tasks")
    result = {}
    unique = set()
    for name, pairs in groups.items():
        if not isinstance(pairs, Sequence) or not pairs:
            raise ValueError(f"Expected a nonempty sequence of PromptPair objects for {name!r}")
        rows = []
        for pair in pairs:
            if not isinstance(pair, PromptPair):
                raise TypeError(f"Expected PromptPair in {name!r}")
            texts = [pair.clean, pair.corrupted, pair.answer]
            if pair.foil is not None:
                texts.append(pair.foil)
            if any(not isinstance(t, str) or not t.strip() for t in texts):
                raise ValueError("Prompts and answer alternatives must be nonblank strings")
            # Explicit token boundaries allow exact control of leading spaces and special tokens.
            ids = tokenizer(texts, add_special_tokens=False, padding=False, truncation=False)[
                "input_ids"
            ]
            if len(ids) != len(texts) or any(not len(seq) for seq in ids):
                raise ValueError("Each prompt and answer must encode to at least one token")
            row = EncodedPair(
                list(ids[0]),
                list(ids[1]),
                list(ids[2]),
                list(ids[3]) if pair.foil is not None else None,
            )
            if row.clean == row.corrupted or row.answer == row.foil:
                raise ValueError("Prompts and answer alternatives must differ after tokenization")
            if max(map(len, ids[:2])) + max(map(len, ids[2:])) > max_length:
                raise ValueError(f"Pair in {name!r} exceeds max_length including its answer")
            keys = {fingerprint(row.clean), fingerprint(row.corrupted)}
            if seen is not None and keys & seen:
                raise ValueError(
                    f"Held-out group {name!r} overlaps the localizer after tokenization"
                )
            if seen is None and keys & unique:
                raise ValueError(f"Duplicate localizer prompt in {name!r}")
            unique.update(keys)
            rows.append(row)
        result[name] = rows
    return result, unique


def _inputs(model, rows):
    device = model.get_input_embeddings().weight.device
    length = max(map(len, rows))
    ids = torch.tensor([row + [0] * (length - len(row)) for row in rows], device=device)
    mask = (
        torch.arange(length, device=device)[None, :]
        < torch.tensor([len(row) for row in rows], device=device)[:, None]
    )
    return ids, mask.long()


def answer_logprobs(model, prompts, candidates, *, average=False):
    """Score parallel branches with equal prompt lengths and padded answer tails."""
    ids, mask = _inputs(model, [p + c for p, c in zip(prompts, candidates, strict=True)])
    start = len(prompts[0])
    # Large-vocabulary LMs can skip the projection for all earlier prompt tokens.
    length = ids.size(1) - start
    try:
        supports_tail = "logits_to_keep" in signature(model.forward).parameters
    except (ValueError, TypeError):
        supports_tail = False
    logits = model(
        input_ids=ids[:, :-1],
        attention_mask=mask[:, :-1],
        use_cache=False,
        return_dict=True,
        **({"logits_to_keep": length} if supports_tail else {}),
    ).logits[:, -length:]
    labels = ids[:, start:].to(logits.device)
    valid = mask[:, start:].to(logits.device).bool()
    scores = logits.float().log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    sums = scores.masked_fill(~valid, 0).sum(dim=1)
    return sums / valid.sum(1) if average else sums


def _margin(model, prompt, row, *, answer_only=False):
    """Attribution always uses the full, unnormalized answer score."""
    candidates = [row.answer] if row.foil is None else [row.answer, row.foil]
    values = answer_logprobs(model, [prompt] * len(candidates), candidates)
    if row.foil is None:
        return values[0]
    return values[0] - (values[1].detach() if answer_only else values[1])


def donor_activations(model, site, prompts, *, columns=None, answers=None):
    """Capture unedited prompt endpoints or aligned teacher-forced branches."""
    captured = {}

    def capture(layer, x):
        if answers is None:
            captured[layer] = x[:, -1].detach().clone()
        else:
            captured[layer] = x.detach()[..., columns[layer]]

    if answers is None:
        ids, mask = _inputs(model, prompts)
    else:
        branches = [p + a for p, a in zip(prompts, answers, strict=True)]
        ids, mask = _inputs(model, branches)
        ids, mask = ids[:, :-1], mask[:, :-1]
    with hooks(model, site, capture, columns):
        getattr(model, "base_model", model)(input_ids=ids, attention_mask=mask, use_cache=False)
    return captured


def _attribution(model, site, row, *, answer_only=False):
    """First-order clean-to-corrupted restoration score at each final prompt unit."""
    clean = donor_activations(model, site, [row.clean])
    activations = {}

    def trace(layer, x):
        if layer in activations:
            raise ValueError("Expected a single invocation per site")
        # A frozen model still needs a differentiation point for its earliest site.
        if not x.requires_grad:
            x = x.detach().requires_grad_()
        activations[layer] = x
        return x

    with torch.enable_grad(), hooks(model, site, trace) as n_layers:
        margin = _margin(model, row.corrupted, row, answer_only=answer_only)
        xs = [activations[i] for i in range(n_layers)]
        grads = torch.autograd.grad(margin, xs)
    values = []
    pos = len(row.corrupted) - 1
    for i, (x, grad) in enumerate(zip(xs, grads, strict=True)):
        original = x[0, pos].detach().float()
        delta = clean[i][0].float() - original
        # Both teacher-forced branches share the same prompt. Their gradients
        # already include the opposite signs from the answer-vs-foil objective.
        contribution = grad[:, pos].float().sum(dim=0) * delta
        values.append(torch.stack([contribution, original + delta * 0.5, delta]).cpu())
    return torch.stack(values, dim=1).numpy()


def attribute(
    model, site, rows, name, top_k, *, positive_only=False, normalize=False, answer_only=False
):
    total = None
    for row in rows:
        value = _attribution(model, site, row, answer_only=answer_only).astype(np.float64)
        total = value if total is None else total + value
    scores, mean, direction = total / len(rows)
    if normalize:
        gap = np.mean(
            [float(_margin(model, r.clean, r) - _margin(model, r.corrupted, r)) for r in rows]
        )
        if abs(gap) < 1e-10:
            raise ValueError(f"Cannot normalize attribution for {name!r} with zero baseline gap")
        scores /= gap
    network = rank(
        name, "clean", ("corrupted",), scores, "attribution", top_k, positive_only=positive_only
    )
    return network, Calibration(mean, direction)
