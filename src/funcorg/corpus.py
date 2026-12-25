"""Prepare a named network from one corpus of grouped records, before loading a model."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from .localization import METHODS
from .pairs import PromptPair
from .presets import Choice, NetworkSpec

_ROLES = ("localizer", "development", "test", "analysis")
_PAIR = {"clean", "corrupted", "answer", "foil"}
_CHOICE = {"prompt", "correct", "incorrect"}
_META = {"id", "group", "split"}


@dataclass(frozen=True)
class PreparedCorpus:
    """The study input, optional k-selection items and a text-free assignment manifest."""

    network: NetworkSpec
    development: tuple[Choice | PromptPair | str, ...]
    manifest: dict


def _read(source):
    if isinstance(source, (str, Path)):
        with Path(source).open(encoding="utf-8") as stream:
            for line, raw in enumerate(stream, 1):
                if raw.strip():
                    try:
                        yield json.loads(raw)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"Invalid JSON on line {line}") from exc
    else:
        yield from source


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected nonblank text for {name}")
    return value


def _pair(row):
    if row.keys() - _PAIR:
        raise ValueError("Expected only clean, corrupted, answer and optional foil")
    clean, corrupted, answer = (_text(row.get(k), k) for k in ("clean", "corrupted", "answer"))
    foil = row.get("foil")
    if foil is not None:
        foil = _text(foil, "foil")
    if clean == corrupted or answer == foil:
        raise ValueError("The two prompts and the answer alternatives must differ")
    return PromptPair(clean, corrupted, answer, foil)


def _options(value, name):
    if isinstance(value, (list, tuple)) and value:
        return tuple(_text(x, name) for x in value)
    return (_text(value, name),)


def _test(value):
    if isinstance(value, str):
        return _text(value, "test")
    if not isinstance(value, Mapping):
        raise TypeError("Provide a test text, choice or prompt pair")
    if "clean" in value:
        return _pair(value)
    if value.keys() != _CHOICE:
        raise ValueError("A choice requires prompt, correct and incorrect")
    right = _options(value["correct"], "correct")
    wrong = _options(value["incorrect"], "incorrect")
    if len(set(right + wrong)) != len(right + wrong):
        raise ValueError("Answer choices must be distinct")
    return Choice(_text(value["prompt"], "prompt"), right, wrong)


def _contrast(fields, role, automatic):
    """Return the actual input and the possible test format for this row."""
    if fields.keys() - {"target", "control", "test"}:
        raise ValueError("Expected target, control and test for a text contrast")
    contrast = test = None
    if automatic or role == "localizer" or fields.keys() & {"target", "control"}:
        contrast = tuple(_text(fields.get(k), k) for k in ("target", "control"))
        if contrast[0] == contrast[1]:
            raise ValueError("Target and control must differ")
    if automatic or role != "localizer" or "test" in fields:
        if "test" not in fields:
            raise ValueError("Supply test items. A text contrast does not specify the behavior.")
        test = _test(fields["test"])
    return (contrast if role == "localizer" else test), test


def _prompts(item):
    if isinstance(item, PromptPair):
        return item.clean, item.corrupted
    if isinstance(item, tuple):
        return item
    return (item.prompt if isinstance(item, Choice) else item,)


def _assign(rows, seed, test_fraction, dev_fraction, *, analysis_fraction=0.0):
    manual = any("split" in r for r in rows)
    if manual:
        if test_fraction is not None or dev_fraction or analysis_fraction:
            raise ValueError("Use explicit splits or automatic fractions, not both")
        roles = {}
        for r in rows:
            role = r.get("split")
            if role not in _ROLES:
                raise ValueError(f"Give every record a split from {_ROLES}")
            if roles.setdefault(r["group"], role) != role:
                raise ValueError("A group spans multiple splits")
        return roles, None

    test_fraction = 0.2 if test_fraction is None else test_fraction
    fractions = (test_fraction, analysis_fraction, dev_fraction)
    if any(type(f) not in (float, int) or not 0 <= f < 1 for f in fractions) or sum(fractions) >= 1:
        raise ValueError("Split fractions must be nonnegative and sum to less than one")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    groups = sorted({r["group"] for r in rows})
    random.Random(seed).shuffle(groups)
    n = len(groups)
    roles = {}
    offset = 0
    for role, fraction in zip(("test", "analysis", "development"), fractions, strict=True):
        end = offset + math.ceil(n * fraction)
        if end >= n:
            raise ValueError("Too few independent groups to leave a localizer split")
        roles.update(dict.fromkeys(groups[offset:end], role))
        offset = end
    roles.update(dict.fromkeys(groups[offset:], "localizer"))
    return roles, seed


def prepare_corpus(
    name: str,
    source: str | Path | Iterable[Mapping],
    *,
    method: str | None = None,
    domain: str | None = None,
    test_fraction: float | None = None,
    dev_fraction: float = 0.0,
    analysis_fraction: float = 0.0,
    seed: int = 42,
) -> PreparedCorpus:
    """Split JSONL or mappings by group, respecting explicit assignments.

    Use prompt pairs or target/control texts with a test item on each row."""
    _text(name, "name")
    if domain is not None:
        _text(domain, "domain")
    rows, ids = [], set()
    for i, item in enumerate(_read(source), 1):
        if not isinstance(item, Mapping):
            raise TypeError(f"Expected an object at record {i}")
        key = _text(item.get("id"), f"record {i} id")
        if key in ids:
            raise ValueError(f"Duplicate id at record {i}")
        ids.add(key)
        rows.append({**item, "group": _text(item.get("group", key), f"record {i} group")})
    if not rows:
        raise ValueError("Provide at least one corpus record")
    roles, used_seed = _assign(
        rows, seed, test_fraction, dev_fraction, analysis_fraction=analysis_fraction
    )
    automatic = used_seed is not None
    requested_method = method
    if method is None:
        method = "attribution" if any("clean" in r for r in rows) else "abs_t"
    if method not in (*METHODS, "attribution"):
        raise ValueError(f"Unsupported method {method!r}")

    splits = {role: [] for role in _ROLES}
    assignments, prompts, kinds = {}, {}, set()
    for i, row in enumerate(rows, 1):
        role = roles[row["group"]]
        assignments[row["id"]] = {"group": row["group"], "split": role}
        fields = {k: v for k, v in row.items() if k not in _META}
        try:
            if role == "analysis" and fields.keys() == {"analysis"}:
                item = _text(fields["analysis"], "analysis")
                test = None
            elif method == "attribution":
                item = test = _pair(fields)
            else:
                item, test = _contrast(fields, role, automatic)
            if test is not None and (automatic or role in ("test", "development")):
                kinds.add((type(test), isinstance(test, PromptPair) and test.foil is None))
            splits[role].append(_prompts(item)[0] if role == "analysis" else item)
            for prompt in _prompts(item):
                if prompt in prompts and (role == "localizer" or prompts[prompt] != role):
                    raise ValueError("Duplicate localizer input or prompt shared across splits")
                prompts[prompt] = role
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Record {i} ({role}): {exc}") from exc

    minimum = 2 if method in ("abs_t", "signed_t") else 1
    localizer = splits["localizer"]
    if len(localizer) < minimum:
        raise ValueError(f"{method} requires at least {minimum} localizer records")
    if not splits["test"] and method != "attribution":
        raise ValueError("Text contrasts need independent test items for validation")
    if len(kinds) > 1:
        raise ValueError("Use one test format per corpus, including one answer convention")
    pairs, targets, controls = (), (), ()
    if method == "attribution":
        pairs = tuple(localizer)
    else:
        targets, controls = zip(*localizer, strict=True)
    network = NetworkSpec(
        name,
        target=targets,
        control=controls,
        pairs=pairs,
        test=tuple(splits["test"]),
        development=tuple(splits["development"]),
        analysis=tuple(splits["analysis"]),
        method=method if method == "attribution" else requested_method,
        domain=domain,
    )
    manifest = {"name": name, "method": method, "seed": used_seed, "assignments": assignments}
    return PreparedCorpus(network, network.development, manifest)
