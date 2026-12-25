"""Network specifications and research material recipes."""

import random
from collections.abc import Sequence
from dataclasses import dataclass, replace

from .datasets import _RECIPES, provenance
from .pairs import PromptPair


@dataclass(frozen=True)
class Choice:
    """Score the best correct completion against the best distractor."""

    prompt: str
    correct: str | Sequence[str]
    incorrect: str | Sequence[str]


@dataclass(frozen=True)
class NetworkSpec:
    """Inputs for one named network, independent of any particular checkpoint."""

    name: str
    target: Sequence[str] = ()
    control: Sequence[str] = ()
    test: Sequence[Choice | PromptPair | str] = ()
    analysis: Sequence[str] = ()
    pairs: Sequence[PromptPair] = ()
    method: str | None = None
    top_k: int | None = None
    domain: str | None = None
    provenance: dict | None = None
    development: Sequence[Choice | PromptPair | str] = ()


def presets() -> tuple[str, ...]:
    """Names accepted directly by localize(networks=...)."""
    return tuple(_RECIPES)


def _contrast(key, data_dir):
    from . import materials

    if key == "language":
        texts = materials.language(data_dir=data_dir)
        return texts["sentences"], texts["nonwords"]
    if key == "theory_of_mind":
        texts = materials.tomloc(data_dir=data_dir)
        return texts["false_belief"], texts["false_photograph"]
    texts = materials.arithmetic()
    return texts["hard"], texts["easy"]


def _behavior(key, task, data_dir, target, control):
    from .materials import bigtom_pairs
    from .modularity import _records

    if task == "bigtom":
        pairs = bigtom_pairs(data_dir=data_dir)
        rows = [
            {
                "id": f"bigtom/{i}",
                "clean": p.clean,
                "corrupted": p.corrupted,
                "answer": p.answer,
                "foil": p.foil,
            }
            for i, p in enumerate(pairs)
        ]
        return rows, {"task": task, "raw": len(rows), "usable": len(rows)}
    rows, audit = _records(task, data_dir, chat=None)
    if key == "multiple_demand":
        # Localizer and test prompts format the same equation differently.
        # Exclude exact operand/operator matches in either direction before splitting.
        equations = {text.partition("Solve ")[2].partition("?")[0] for text in target + control}

        def distinct(row):
            return all(
                row[side].partition("What is the answer of ")[2].partition(" =")[0] not in equations
                for side in ("clean", "corrupted")
            )

        rows = [row for row in rows if distinct(row)]
        audit["skipped"]["shared_equations"] = audit["usable"] - len(rows)
        audit["usable"] = len(rows)
    return rows, audit


def preset(
    key: str, *, data_dir=None, seed=42, limit=None, dev_fraction=0.1, **overrides
) -> NetworkSpec:
    """Reserve test, analysis and development groups. Limit caps each role after splitting."""
    from .corpus import _assign

    if key not in _RECIPES:
        raise ValueError(
            f"Unknown preset {key!r}. Choose from {presets()} or supply a NetworkSpec."
        )
    if limit is not None and (type(limit) is not int or limit < 2):
        raise ValueError("limit must be an integer of at least 2")
    source, task = _RECIPES[key]
    target, control = _contrast(key, data_dir)
    rows, audit = _behavior(key, task, data_dir, target, control)
    # Keep the same test and analysis groups when the development fraction changes.
    for row in rows:
        row.setdefault("group", row["id"])
    roles, _ = _assign(rows, seed, 0.2, dev_fraction, analysis_fraction=0.1)

    rng = random.Random(seed)

    def shuffled(items):
        items = list(dict.fromkeys(items))
        rng.shuffle(items)
        return items

    ids = {role: [] for role in ("pairs", "analysis", "test")}
    for row in rows:
        role = roles[row["group"]]
        ids[role if role in ("test", "analysis") else "pairs"].append(row["id"])
    by_id = {
        row["id"]: PromptPair(row["clean"], row["corrupted"], row["answer"], row["foil"])
        for row in rows
    }
    # Shuffle the original three partitions first to preserve fixed-k samples.
    ids = {role: shuffled(items) for role, items in ids.items()}
    dev = {r["id"] for r in rows if roles[r["group"]] == "development"}
    ids["development"] = [i for i in ids["pairs"] if i in dev]
    ids["pairs"] = [i for i in ids["pairs"] if i not in dev]
    ids = {role: tuple(items[:limit]) for role, items in ids.items()}
    selected_target = tuple(shuffled(target)[:limit])
    selected_control = tuple(shuffled(control)[:limit])
    audit.update(
        contrast_unique=[len(set(target)), len(set(control))],
        source_files=provenance(key),
        contrast=source or "Jamaa et al. MDLocDataset",
        seed=seed,
        limit=limit,
        ids=ids,
        dev_fraction=dev_fraction,
        contrast_raw=[len(target), len(control)],
        contrast_used=[len(selected_target), len(selected_control)],
        overrides=sorted(overrides),
    )
    spec = NetworkSpec(
        key,
        target=selected_target,
        control=selected_control,
        pairs=tuple(by_id[i] for i in ids["pairs"]),
        development=tuple(by_id[i] for i in ids["development"]),
        domain=key,
        test=tuple(by_id[i] for i in ids["test"]),
        analysis=tuple(by_id[i].clean for i in ids["analysis"]),
        provenance=audit,
    )
    return replace(spec, **overrides)
