"""Resolve examples and user-defined contrasts into a single within-model study."""

from collections.abc import Sequence
from dataclasses import replace

import torch

from ._inference import check_names, collect, encode, inference
from .corpus import PreparedCorpus
from .localization import METHODS, Contrast, select
from .pairs import _margin, attribute, encode_pairs, fingerprint
from .presets import NetworkSpec, preset
from .study import Study, _validate


def _prepare_pairs(model, tokenizer, spec, max_length, threshold, aligned_only):
    groups, seen = encode_pairs(tokenizer, {spec.name: spec.pairs}, max_length)
    items = list(zip(spec.pairs, groups[spec.name], strict=True))
    if aligned_only:
        items = [(pair, row) for pair, row in items if len(row.clean) == len(row.corrupted)]
        if not items:
            raise ValueError(f"No aligned prompt pairs for {spec.name!r}")
    stats = {"provided": len(spec.pairs), "eligible": len(items)}
    if threshold is not None:
        if any(row.foil is None for _, row in items):
            raise ValueError("Both-correct filtering requires two possible answers")
        correct = [
            (pair, row)
            for pair, row in items
            if _margin(model, row.clean, row) > 0 and _margin(model, row.corrupted, row) < 0
        ]
        rate = len(correct) / len(items)
        stats["both_correct"] = rate
        if not correct or rate < threshold:
            raise ValueError(
                f"{spec.name!r} both-correct rate {rate:.3f} is insufficient for filtering"
            )
        items = correct
    stats["retained"] = len(items)
    # Reserve all screened prompts, but only reuse retained pairs for transfer.
    retained, rows = zip(*items, strict=True)
    return rows, stats, seen, retained


def fit_networks(
    model,
    tokenizer,
    networks,
    *,
    site,
    method,
    top_k,
    fraction,
    positive_only,
    pooling,
    batch_size,
    max_length,
    normalize,
    answer_only,
    min_both_correct,
    aligned_only,
):
    if isinstance(networks, str) or not isinstance(networks, Sequence) or len(networks) < 2:
        raise ValueError(
            "Pass at least two presets, prepared corpora or NetworkSpec objects in networks"
        )
    specs = {}
    for entry in networks:
        spec = preset(entry) if isinstance(entry, str) else entry
        if isinstance(spec, PreparedCorpus):
            spec = replace(spec.network, development=spec.development, provenance=spec.manifest)
        if not isinstance(spec, NetworkSpec):
            raise TypeError("Expected a preset name, PreparedCorpus or NetworkSpec")
        if spec.name in specs:
            raise ValueError(f"Duplicate network name {spec.name!r}")
        if spec.domain is not None and (
            not isinstance(spec.domain, str) or not spec.domain.strip()
        ):
            raise ValueError("domain must be a nonempty string")
        specs[spec.name] = spec
    check_names(specs, "networks")
    if fraction is not None and (
        top_k is not None or type(fraction) is not float or not 0 < fraction <= 1
    ):
        raise ValueError("Choose one of top_k or fraction in (0, 1]")
    if min_both_correct is not None and not 0 <= min_both_correct <= 1:
        raise ValueError("min_both_correct must be in [0, 1]")
    if pooling not in ("mean", "last_token", "hidden_last_token"):
        raise ValueError("Choose mean, last_token or hidden_last_token pooling")
    if pooling == "hidden_last_token" and site != "residual":
        raise ValueError("hidden_last_token requires site='residual'")
    _validate(model, site, 1 if top_k is None else top_k, batch_size, max_length)
    fitted, sizes, seen, filters = {}, {}, {}, {}
    methods = {}
    for name, spec in specs.items():
        default = "attribution" if spec.pairs and not spec.target else "abs_t"
        chosen = spec.method if spec.method is not None else method
        if chosen is None:
            chosen = default
        if chosen == "attribution" and not spec.pairs:
            raise ValueError(f"Attribution requires paired localizer prompts for {name!r}.")
        if chosen in METHODS and (not spec.target or not spec.control):
            raise ValueError(f"{chosen} requires target and control texts for {name!r}.")
        methods[name] = chosen
    if any(m not in (*METHODS, "attribution") for m in methods.values()):
        raise ValueError(f"Choose a localization method from {(*METHODS, 'attribution')}")
    if "attribution" not in methods.values() and (
        normalize or answer_only or min_both_correct is not None or aligned_only
    ):
        raise ValueError("Pair-specific options require attribution localization")
    with inference(model):
        for name, spec in specs.items():
            chosen = methods[name]
            if spec.top_k is not None and (type(spec.top_k) is not int or spec.top_k < 1):
                raise ValueError(f"Invalid top_k for {name!r}")
            budget = spec.top_k if spec.top_k is not None else (fraction or top_k)
            if budget is None:
                raise ValueError(f"Specify top_k or fraction for {name!r}")
            if chosen == "attribution":
                if torch.is_inference_mode_enabled():
                    raise ValueError(
                        "Attribution requires gradients outside torch.inference_mode()"
                    )
                rows, audit, seen[name], retained = _prepare_pairs(
                    model, tokenizer, spec, max_length, min_both_correct, aligned_only
                )
                specs[name] = replace(spec, pairs=retained)
                filters[name] = audit
                sizes[name] = len(rows)
                fitted[name] = attribute(
                    model,
                    site,
                    rows,
                    name,
                    budget,
                    positive_only=positive_only,
                    normalize=normalize,
                    answer_only=answer_only,
                )
                continue
            groups = encode(
                tokenizer,
                {"target": spec.target, "control": spec.control},
                batch_size=batch_size,
                max_length=max_length,
                held_out=False,
            )
            if chosen in ("abs_t", "signed_t") and min(map(len, groups.values())) < 2:
                raise ValueError(f"Supply two or more texts on each side of {name!r}")
            keys = [fingerprint(row) for group in groups.values() for row in group]
            if len(keys) != len(set(keys)):
                raise ValueError(
                    f"Duplicate localizer sequence in {name!r}. Check tokenizer coverage."
                )
            seen[name] = set(keys)
            sizes[name] = {k: len(v) for k, v in groups.items()}
            stats = {
                k: collect(model, tokenizer, v, batch_size, site, pooling)
                for k, v in groups.items()
            }
            fitted[name] = select(
                stats,
                name,
                Contrast("target", "control", chosen),
                budget,
                positive_only=positive_only,
            )
    return Study(
        model,
        tokenizer,
        site,
        batch_size,
        max_length,
        {name: item[0] for name, item in fitted.items()},
        sizes,
        pooling,
        {name: item[1] for name, item in fitted.items()},
        set.union(*seen.values()),
        _specs=specs,
        _by_network=seen,
        settings={
            "fraction": fraction,
            "positive_only": positive_only,
            "normalize_attribution": normalize,
            "answer_only": answer_only,
            "min_both_correct": min_both_correct,
            "aligned_only": aligned_only,
            "pair_filter": filters,
            "materials": {
                name: {**spec.provenance, "method": methods[name]}
                for name, spec in specs.items()
                if spec.provenance
            },
            "domains": {k: spec.domain for k, spec in specs.items()},
            "localizer_pooling": {
                name: "last_prompt" if m == "attribution" else pooling
                for name, m in methods.items()
            },
        },
    )
