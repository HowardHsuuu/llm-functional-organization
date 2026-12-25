"""Prepare paired prompts with task-specific templates and group IDs."""

import hashlib
import json
import random
from dataclasses import replace

from .corpus import PreparedCorpus, prepare_corpus
from .datasets import _DOMAINS, cached, modularity_tasks, provenance


def _prompt(row, side, config, chat):
    suffix = config.get("suffix") or ""
    suffix = suffix.replace("{correct_answer}", row[f"{side}_correct"]).replace(
        "{incorrect_answer}", row[f"{side}_incorrect"]
    )
    message = (
        (config.get("prefix") or "")
        + row[f"{side}_problem"]
        + (config.get("concatenation") or "")
        + (" " + suffix if suffix else "")
    )
    return chat(message) if chat and not config.get("force_base_evaluation") else message


def _group(row, index):
    # Stable opaque IDs keep words, stories and template text out of reports.
    if "template_id" in row:
        family = ["template", row["template_id"]]
    elif "source_pairID" in row:
        family = [row["paradigm"], row["source_pairID"]]
    elif "nonce_singular" in row:
        family = ["nonce", row["nonce_singular"]]
    else:
        return str(index)
    return hashlib.sha256(json.dumps(family).encode()).hexdigest()[:24]


def _records(task, data_dir, chat, *, distinct_scenarios=True):
    if task not in modularity_tasks():
        raise ValueError(f"Unknown paired task {task!r}. See modularity_tasks().")
    config_file, data_file = cached(task, data_dir)
    config = json.loads(config_file.read_bytes())[task]
    if config["path"] != data_file.name:
        raise ValueError(f"Unexpected task path for {task}")
    rows = json.loads(data_file.read_bytes())
    skipped = {"tied_answers": 0, "duplicate_prompts": 0}
    records, seen, scenarios = [], set(), set()
    for i, row in enumerate(rows):
        answer, foil = row["clean_correct"], row["clean_incorrect"]
        if (answer, foil) != (row["corrupted_incorrect"], row["corrupted_correct"]):
            raise ValueError(f"Non-reversing answers in {task} row {i}")
        if answer == foil:
            skipped["tied_answers"] += 1
            continue
        clean = _prompt(row, "clean", config, chat)
        corrupted = _prompt(row, "corrupted", config, chat)
        if clean == corrupted or clean in seen or corrupted in seen:
            skipped["duplicate_prompts"] += 1
            continue
        # Repeated target scenarios can have different few-shot demonstrations.
        targets = {v for k, v in row.items() if k.endswith("_scenario")}
        if distinct_scenarios and targets & scenarios:
            skipped["shared_scenarios"] = skipped.get("shared_scenarios", 0) + 1
            continue
        scenarios.update(targets)
        seen.update((clean, corrupted))
        records.append(
            {
                "id": f"{task}/{i}",
                "group": _group(row, i),
                "clean": clean,
                "corrupted": corrupted,
                "answer": answer,
                "foil": foil,
            }
        )
    audit = {
        "task": task,
        "domain_code": modularity_tasks()[task],
        "source_files": provenance(task),
        "raw": len(rows),
        "skipped": skipped,
        "usable": len(records),
        "prompt_format": "chat" if chat and not config.get("force_base_evaluation") else "base",
    }
    return records, audit


def modularity_records(task: str, *, data_dir=None, chat=None) -> list[dict]:
    """Read filtered, unsplit records for custom grouping, splits or JSONL export."""
    return _records(task, data_dir, chat)[0]


def load_modularity(task: str, **options) -> PreparedCorpus:
    """Load one cached paired task with grouped splits."""
    return load_modularity_tasks(task, **options)[0]


def load_modularity_tasks(
    *tasks: str,
    data_dir=None,
    seed=42,
    limit=None,
    test_fraction=None,
    dev_fraction=0.0,
    chat=None,
) -> tuple[PreparedCorpus, ...]:
    """Prepare paired tasks separately, excluding shared prompts before splitting.

    Pass chat(message) for optional formatting and limit for a sample per task."""
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("Choose distinct paired task names")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be a positive integer")
    sources = [
        _records(task, data_dir, chat, distinct_scenarios=test_fraction != 0 or dev_fraction != 0)
        for task in tasks
    ]
    # Within each task, _records already ensures each prompt occurs only once.
    seen, shared = set(), set()
    for rows, _ in sources:
        prompts = {row[side] for row in rows for side in ("clean", "corrupted")}
        shared.update(seen & prompts)
        seen.update(prompts)

    results = []
    for task, (rows, audit) in zip(tasks, sources, strict=True):
        if shared:
            rows = [
                row for row in rows if row["clean"] not in shared and row["corrupted"] not in shared
            ]
            audit["skipped"]["cross_task_prompts"] = audit["usable"] - len(rows)
            audit["usable"] = len(rows)
        if limit is not None:
            rows = random.Random(seed).sample(rows, min(limit, len(rows)))
        part = prepare_corpus(
            task,
            rows,
            method="attribution",
            domain=_DOMAINS[audit["domain_code"]],
            seed=seed,
            test_fraction=test_fraction,
            dev_fraction=dev_fraction,
        )
        manifest = {**part.manifest, **audit, "limit": limit, "joint_tasks": list(tasks)}
        results.append(
            replace(part, manifest=manifest, network=replace(part.network, provenance=manifest))
        )
    return tuple(results)
