"""Select cached materials by role or split a curated pool of sources."""

import random
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict

from . import materials
from .benchmarks import _blimp, _envent, _key, _parquet
from .corpus import PreparedCorpus, _assign, _prompts, _test, _text
from .datasets import _COLLECTIONS, _DOMAINS, modularity_tasks, provenance
from .localization import METHODS
from .modularity import modularity_records
from .pairs import PromptPair
from .presets import NetworkSpec

_SOURCES = {
    "langloc": ("language", ("contrast",)),
    "blimp": ("language", ("choice",)),
    "arithmetic": ("multiple_demand", ("contrast",)),
    "math_difficulty": ("multiple_demand", ("contrast",)),
    "math": ("multiple_demand", ("choice",)),
    "prontoqa": ("multiple_demand", ("choice",)),
    "arc_challenge": ("multiple_demand", ("choice",)),
    "tomloc": ("theory_of_mind", ("contrast",)),
    "bigtom": ("theory_of_mind", ("contrast", "pair")),
    "tomi": ("theory_of_mind", ("choice",)),
    "exploretom": ("theory_of_mind", ("choice",)),
    "pain": ("emotion", ("contrast",)),
    "envent": ("emotion", ("contrast", "choice")),
    "envent_validation": ("emotion", ("contrast", "choice")),
    **{k: ("language", ("contrast", "choice")) for k in _COLLECTIONS if k.startswith("blimp_")},
    **{k: (_DOMAINS[d], ("pair",)) for k, d in modularity_tasks().items()},
}


def catalog(domain: str | None = None) -> dict:
    """List dataset names, domains, formats and pinned sources without downloading."""
    entries = {
        key: {"domain": label, "formats": formats, "source_files": provenance(key)}
        for key, (label, formats) in sorted(_SOURCES.items())
        if domain is None or label == domain
    }
    if not entries:
        raise ValueError(
            f"Unknown domain {domain!r}. Choose from {sorted({d for d, _ in _SOURCES.values()})}"
        )
    return entries


def _contrast(source, data_dir, seed):
    if source == "langloc":
        groups = materials.language(data_dir=data_dir)
        return groups["sentences"], groups["nonwords"]
    if source == "tomloc":
        groups = materials.tomloc(data_dir=data_dir)
        return groups["false_belief"], groups["false_photograph"]
    if source == "pain":
        groups = materials.pain(data_dir=data_dir)
        return groups["emotion_pain"], groups["physical_pain"]
    if source == "arithmetic":
        groups = materials.arithmetic()
    else:
        groups = materials.math_difficulty(data_dir=data_dir, seed=seed)
    return groups["hard"], groups["easy"]


def _read_source(source, data_dir, seed):
    if source in modularity_tasks():
        for row in modularity_records(source, data_dir=data_dir):
            group = row.pop("group")
            if group.isdigit():
                group = f"{source}/{group}"
            yield {"id": row.pop("id"), "group": group, "test": row}
    elif _SOURCES[source][1] == ("contrast",):
        for side, texts in zip(
            ("target", "control"), _contrast(source, data_dir, seed), strict=True
        ):
            for i, text in enumerate(dict.fromkeys(texts)):
                yield {"id": f"{source}/{side}/{i}", side: text}
    elif source == "bigtom":
        for i, p in enumerate(materials.bigtom_pairs(data_dir=data_dir)):
            yield {
                "id": f"{source}/{i}",
                "target": p.corrupted + p.foil,
                "control": p.clean + p.answer,
                "test": asdict(p),
            }
    elif source in ("math", "tomi", "blimp"):
        reader = {"math": materials.math_mc, "tomi": materials.tomi, "blimp": materials.blimp}[
            source
        ]
        for i, item in enumerate(reader(data_dir=data_dir)):
            group = item.prompt.partition("\nQuestion:")[0] if source == "tomi" else item.prompt
            yield {"id": f"{source}/{i}", "group": _key(group), "test": asdict(item)}
    elif source.startswith("blimp_"):
        yield from _blimp(source, data_dir, seed)
    elif source.startswith("envent"):
        yield from _envent(source, data_dir)
    else:
        yield from _parquet(source, data_dir, seed)


def _names(value):
    if value is None:
        return ()
    result = (value,) if isinstance(value, str) else tuple(value)
    if not result or any(not isinstance(k, str) or k not in _SOURCES for k in result):
        raise ValueError("Select one or more dataset IDs from fo.catalog()")
    return result


def catalog_records(*sources: str, data_dir=None, seed=42) -> list[dict]:
    """Read unsplit rows with source, id, group and available target, control or test fields."""
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if len(set(_names(sources))) != len(sources):
        raise ValueError("Select each dataset once. Use pool to split a shared source.")
    rows = []
    for source in sources:
        for row in _read_source(source, data_dir, seed):
            rows.append({"source": source, "group": row["id"], **row})
    return rows


def _partition(rows, plan, seed, test_fraction, dev_fraction, analysis_fraction):
    pool = [r for r in rows if plan[r["source"]] == "pool"]
    if not pool:
        if test_fraction is not None or dev_fraction or analysis_fraction:
            raise ValueError("Split fractions require a pool")
        return {}
    if analysis_fraction and "analysis" in plan.values():
        raise ValueError("Choose an analysis source or analysis_fraction")
    if "test" in plan.values() or "development" in plan.values():
        raise ValueError("Choose explicit development/test sources or a pool")
    if "localizer" not in plan.values():
        return _assign(
            pool, seed, test_fraction, dev_fraction, analysis_fraction=analysis_fraction
        )[0]
    # With a separate localizer the unsampled remainder is the final test.
    if test_fraction is not None:
        raise ValueError("Use dev_fraction alone or with analysis_fraction. The rest goes to test.")
    roles = _assign(pool, seed, 0, dev_fraction, analysis_fraction=analysis_fraction)[0]
    return {group: "test" if role == "localizer" else role for group, role in roles.items()}


def _stimuli(row, item):
    for side in ("target", "control"):
        if side in row:
            text = _text(row[side], side)
            yield text
            if row["source"] == "arithmetic":
                yield text.partition("Solve ")[2].partition("?")[0]
    if item is not None:
        for prompt in _prompts(item):
            yield prompt
            if row["source"] == "math":
                yield prompt.rsplit("\nA. ", 1)[0]
            elif row["source"] == "add_sub_2op_symbolic" and "What is the answer of " in prompt:
                yield prompt.partition("What is the answer of ")[2].partition(" =")[0]


def _remove_shared(rows, plan, items):
    """Exclude both copies of a stimulus shared by different pooled sources."""
    if list(plan.values()).count("pool") < 2:
        return rows, []
    owners, shared = {}, set()
    keys = {}
    for row in rows:
        source, key = row["source"], row["id"]
        if plan[source] == "pool":
            keys[key] = {_key(text) for text in _stimuli(row, items[key])}
            for digest in keys[key]:
                if owners.setdefault(digest, source) != source:
                    shared.add(digest)
    excluded = {key for key, prompts in keys.items() if prompts & shared}
    kept = [r for r in rows if r["id"] not in excluded]
    if {r["source"] for r in kept} != set(plan):
        raise ValueError("Shared stimuli exhausted a pooled source. Check the selected datasets.")
    return kept, sorted(excluded)


def _curated(rows, curate):
    original = {r["id"]: r["source"] for r in rows}
    if curate is not None:
        rows = list(curate(rows))
    seen = set()
    for row in rows:
        if not isinstance(row, Mapping) or row.keys() - {
            "source",
            "id",
            "group",
            "target",
            "control",
            "test",
        }:
            raise ValueError("Expected catalog records after curation")
        key = _text(row.get("id"), "id")
        _text(row.get("group"), "group")
        if key in seen or key not in original or original[key] != row.get("source"):
            raise ValueError("Preserve unique catalog IDs and sources during curation")
        seen.add(key)
    if {r["source"] for r in rows} != set(original.values()):
        raise ValueError("Curation removed every record from a selected source")
    return rows


def _validated_items(rows, plan, method, test_fraction, dev_fraction):
    local_role = "localizer" if "localizer" in plan.values() else "pool"
    if method is None:
        local = (r for r in rows if plan[r["source"]] == local_role)
        method = "abs_t" if all("target" in r or "control" in r for r in local) else "attribution"
    if method not in (*METHODS, "attribution"):
        raise ValueError(f"Unsupported method {method!r}")
    pool_tests = local_role == "localizer" or test_fraction != 0 or dev_fraction != 0
    kinds, items = set(), {}
    for row in rows:
        source = row["source"]
        role = plan[source]
        item = _test(row["test"]) if "test" in row else None
        contrast = "target" in row or "control" in row
        if role == local_role:
            compatible = isinstance(item, PromptPair) if method == "attribution" else contrast
            if not compatible:
                raise ValueError(
                    f"{source} cannot localize with {method}. Check fo.catalog() formats."
                )
        if role in ("test", "development") or (role == "pool" and pool_tests):
            if item is None:
                raise ValueError(f"{source} lacks test items. Supply a separate test dataset.")
            kinds.add((type(item), isinstance(item, PromptPair) and item.foil is None))
        if role == "analysis" and item is None and not contrast:
            raise ValueError(f"{source} lacks analysis texts.")
        items[row["id"]] = item
    if len(kinds) > 1:
        raise ValueError("Use one test format and answer convention per network")
    return method, items


def _limit_rows(rows, plan, splits, limit, seed):
    """Cap each role after splitting, sampling independent contrast sides separately."""
    buckets = defaultdict(list)
    for row in rows:
        role = plan[row["source"]]
        if role == "pool":
            role = splits[row["group"]]
        if role == "localizer":
            if "target" in row and "control" not in row:
                role = "target"
            elif "control" in row and "target" not in row:
                role = "control"
        buckets[role].append(row["id"])
    chosen = set()
    for role, ids in buckets.items():
        chosen.update(random.Random(f"{seed}/{role}").sample(sorted(ids), min(limit, len(ids))))
    return chosen


Sources = str | Sequence[str]


def prepare_network(
    name: str,
    *,
    localizer: Sources | None = None,
    development: Sources | None = None,
    test: Sources | None = None,
    analysis: Sources | None = None,
    pool: Sources | None = None,
    curate: Callable[[list[dict]], Iterable[Mapping]] | None = None,
    method: str | None = None,
    domain: str | None = None,
    seed: int = 42,
    limit: int | None = None,
    test_fraction: float | None = None,
    dev_fraction: float = 0.0,
    analysis_fraction: float = 0.0,
    data_dir=None,
) -> PreparedCorpus:
    """Assign named sources to roles or curate a pool before splitting it by group.

    A separate localizer leaves the pool for behavior. Limit caps each role after splitting.
    """
    _text(name, "name")
    if limit is not None and (type(limit) is not int or limit < 2):
        raise ValueError("limit must be an integer of at least 2")
    if domain is not None:
        _text(domain, "domain")
    inputs = {
        "localizer": localizer,
        "development": development,
        "test": test,
        "analysis": analysis,
        "pool": pool,
    }
    selections = [(source, role) for role, value in inputs.items() for source in _names(value)]
    if localizer is None and pool is None:
        raise ValueError("Provide a localizer or a pool")
    plan = dict(selections)
    if len(plan) != len(selections):
        raise ValueError("Select each dataset once. Use pool to split a shared source.")
    rows = catalog_records(*plan, data_dir=data_dir, seed=seed)
    counts = Counter(r["source"] for r in rows)
    if counts.keys() != plan.keys():
        raise ValueError("A selected dataset has no usable rows")
    rows = _curated(rows, curate)
    requested_method = method
    method, items = _validated_items(rows, plan, method, test_fraction, dev_fraction)
    rows, excluded = _remove_shared(rows, plan, items)
    splits = _partition(rows, plan, seed, test_fraction, dev_fraction, analysis_fraction)

    selected = _limit_rows(rows, plan, splits, limit, seed) if limit is not None else None
    assignments, groups, stimuli = {}, {}, {}
    targets, controls, pairs, texts = [], [], [], []
    held_out = {"test": [], "development": []}
    local_prompts = set()
    for row in rows:
        source, group = row["source"], row["group"]
        role = plan[source]
        if role == "pool":
            role = splits[group]
        item = items[row["id"]]
        contrast = [row[k] for k in ("target", "control") if k in row]
        if groups.setdefault(group, role) != role:
            raise ValueError("A group spans multiple roles")
        for text in _stimuli(row, item):
            if stimuli.setdefault(_key(text), role) != role:
                raise ValueError(
                    f"Shared stimulus across roles in {source}. Filter or group related records."
                )
        if selected is not None and row["id"] not in selected:
            continue
        if role == "localizer":
            if method == "attribution":
                pairs.append(item)
                prompts = _prompts(item)
            else:
                if "target" in row:
                    targets.append(row["target"])
                if "control" in row:
                    controls.append(row["control"])
                prompts = contrast
            for prompt in prompts:
                if prompt in local_prompts:
                    raise ValueError(f"Duplicate localizer input in {source}")
                local_prompts.add(prompt)
        elif role == "analysis":
            texts.extend(_prompts(item)[:1] if item is not None else contrast)
        else:
            held_out[role].append(item)
        assignments[row["id"]] = {"source": source, "group": group, "split": role}

    minimum = 2 if method in ("abs_t", "signed_t") else 1
    if not pairs and min(len(targets), len(controls)) < minimum:
        raise ValueError(f"{method} needs at least {minimum} texts on each side")
    if pool is not None and not held_out["test"] and not pairs:
        raise ValueError("Supply test items or use a dedicated localizer for overlap only")
    local_role = "localizer" if localizer is not None else "pool"
    labels = {_SOURCES[k][0] for k, role in plan.items() if role == local_role}
    if domain is None and len(labels) == 1:
        domain = labels.pop()
    manifest = {
        "name": name,
        "method": method,
        "seed": seed,
        "sources": plan,
        "source_files": {k: v for source in plan for k, v in provenance(source).items()},
        "available": dict(counts),
        "limit": limit,
        "curated": curate is not None,
        "excluded_shared_ids": excluded,
        "test_fraction": (0.2 if test_fraction is None else test_fraction)
        if pool is not None and localizer is None
        else None,
        "dev_fraction": dev_fraction,
        "analysis_fraction": analysis_fraction,
        "assignments": assignments,
    }
    spec = NetworkSpec(
        name,
        target=tuple(targets),
        control=tuple(controls),
        pairs=tuple(pairs),
        test=tuple(held_out["test"]),
        analysis=tuple(texts),
        method=method if method == "attribution" else requested_method,
        domain=domain,
        provenance=manifest,
        development=tuple(held_out["development"]),
    )
    return PreparedCorpus(spec, spec.development, manifest)
