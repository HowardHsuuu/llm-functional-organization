"""Prepare independent behavioral tests and score interventions in either direction."""

from collections import defaultdict
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np

from ._inference import encode, mean_logprob
from .interventions import PAIRED
from .pairs import answer_logprobs, donor_activations, encode_pairs, fingerprint
from .presets import Choice


def _options(text):
    return [text] if isinstance(text, str) else list(text)


def _choice(study, item):
    right, wrong = _options(item.correct), _options(item.incorrect)
    texts = [item.prompt, *right, *wrong]
    if not right or not wrong or any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("Choices require a prompt, correct answers and distractors")
    ids = study.tokenizer(texts, add_special_tokens=False, padding=False, truncation=False)[
        "input_ids"
    ]
    prompt, *options = map(list, ids)
    if not prompt or any(not opt or len(prompt) + len(opt) > study.max_length for opt in options):
        raise ValueError("Empty or overlength token sequence in choice item")
    if len(set(map(tuple, options))) != len(options):
        raise ValueError("Choices must be distinct after tokenization")
    return prompt, options, len(right)


@dataclass
class Task:
    kind: str
    rows: list
    keys: set
    metric: str
    chance: float | None


def prepare(study, name, items, metric, intervention, position):
    if not isinstance(items, Sequence) or isinstance(items, str) or not items:
        raise ValueError(f"Supply held-out test items for {name!r}")
    if len({type(item) for item in items}) != 1:
        raise ValueError(f"Use one test item type within {name!r}")
    if isinstance(items[0], str):
        if intervention in PAIRED or metric not in ("auto", "mean_logprob") or position != "all":
            raise ValueError(
                "Text tests require mean_logprob, all positions and a static intervention"
            )
        rows = encode(
            study.tokenizer,
            {name: items},
            batch_size=study.batch_size,
            max_length=study.max_length,
            held_out=True,
        )[name]
        return Task("text", rows, {fingerprint(r) for r in rows}, "mean_logprob", None)
    if isinstance(items[0], Choice):
        if intervention in PAIRED or metric not in ("auto", "margin", "accuracy"):
            raise ValueError("Use PromptPair tests for patching or both-correct accuracy")
        rows = [_choice(study, item) for item in items]
        chance = float(np.mean([n / len(options) for _, options, n in rows]))
        return Task(
            "choice",
            rows,
            {fingerprint(r[0]) for r in rows},
            "margin" if metric == "auto" else metric,
            chance,
        )
    if metric not in ("auto", "margin", "accuracy", "both_correct", "normalized_margin"):
        raise ValueError(f"Unsupported paired metric {metric!r}")
    # Test items can reuse a prompt with different alternatives. Validation
    # checks the full set of keys against the appropriate source networks.
    groups, keys = encode_pairs(study.tokenizer, {name: items}, study.max_length, seen=set())
    rows = groups[name]
    shared = any(r.foil is None for r in rows)
    if shared and intervention == "restore":
        raise ValueError(
            "Restoration requires a foil. Use patch for a shared continuation "
            "to swap activations in both directions."
        )
    if (
        position == "all"
        and intervention in PAIRED
        and any(len(r.clean) != len(r.corrupted) for r in rows)
    ):
        raise ValueError(f"All-position patching needs aligned prompt lengths in {name!r}")
    if shared:
        if not all(r.foil is None for r in rows) or metric in ("both_correct", "normalized_margin"):
            raise ValueError(
                "Use separate tasks for shared answers. Both-correct needs two answers."
            )
        return Task("shared", rows, keys, "margin" if metric == "auto" else metric, 0.5)
    return Task(
        "pair",
        rows,
        keys,
        "margin" if metric == "auto" else metric,
        0.25 if metric == "both_correct" else 0.5,
    )


def _scores(study, prompts, answers, edit, position, average, sources=None):
    """Each row is one answer branch. A batch has a common prompt endpoint."""
    context = nullcontext()
    if edit is not None:
        donor = None
        if edit.kind in PAIRED:
            donor = donor_activations(
                study.model,
                study.site,
                sources,
                columns=edit.columns,
                answers=answers if position == "all" else None,
            )
        last = len(prompts[0]) - 1 if position == "last_prompt" else None
        context = edit.apply(study.model, study.site, last=last, donor=donor)
    with context:
        values = answer_logprobs(study.model, prompts, answers, average=average)
    return values.detach().cpu().numpy().astype(float)


def _choice_margins(study, rows, edit, position, average):
    prompts = [p for p, opts, _ in rows for _ in opts]
    answers = [a for _, opts, _ in rows for a in opts]
    values = _scores(study, prompts, answers, edit, position, average)
    offset = 0
    for _, opts, n in rows:
        block = values[offset : offset + len(opts)]
        yield block[:n].max() - block[n:].max()
        offset += len(opts)


def _pair_margins(study, task, rows, edit, position, restore, average):
    shared = task.kind == "shared"
    branches = [r for r in rows for _ in range(1 if shared else 2)]
    clean = [r.clean for r in branches]
    corrupted = [r.corrupted for r in branches]
    answers = [a for r in rows for a in (r.answer, r.foil) if a is not None]

    def run(prompts, sources):
        scores = _scores(study, prompts, answers, edit, position, average, sources)
        return scores if shared else scores[::2] - scores[1::2]

    if shared:
        # Accuracy and margin always compare the same conditional probabilities.
        return run(clean, corrupted) - run(corrupted, clean)
    if task.metric == "both_correct":
        return np.minimum(run(clean, corrupted), -run(corrupted, clean))
    return run(corrupted, clean) if restore else run(clean, corrupted)


def score_task(study, task, edit, position, restore, average):
    if task.kind == "text":
        context = nullcontext() if edit is None else edit.apply(study.model, study.site)
        with context:
            value = mean_logprob(study.model, study.tokenizer, task.rows, study.batch_size)
        return value, None
    buckets = defaultdict(list)
    for row in task.rows:
        key = len(row[0]) if task.kind == "choice" else (len(row.clean), len(row.corrupted))
        buckets[key].append(row)
    margins = []
    for bucket in buckets.values():
        for start in range(0, len(bucket), study.batch_size):
            rows = bucket[start : start + study.batch_size]
            if task.kind == "choice":
                margins.extend(_choice_margins(study, rows, edit, position, average))
            else:
                margins.extend(_pair_margins(study, task, rows, edit, position, restore, average))
    if not np.isfinite(margins).all():
        raise ValueError("Non-finite answer margin")
    accuracy = float(np.mean(np.asarray(margins) > 0))
    value = accuracy if task.metric in ("accuracy", "both_correct") else float(np.mean(margins))
    return value, accuracy
