from __future__ import annotations

from pathlib import Path

from brainlike_eval.data.loaders import CATEGORIES, load_analysis_sets, load_localizers
from brainlike_eval.data.schemas import Sample
from brainlike_eval.io import save_json
from brainlike_eval.models.hidden_states import extract_dataset, load_model_and_tokenizer


def prepare_data(config: dict, *, debug: bool = False) -> tuple[dict[str, tuple[list[Sample], list[Sample]]], dict[str, list[Sample]]]:
    return load_localizers(config, debug=debug), load_analysis_sets(config, debug=debug)


def write_data_manifest(
    localizers: dict[str, tuple[list[Sample], list[Sample]]],
    analysis_sets: dict[str, list[Sample]],
    path: str | Path,
) -> dict:
    manifest = {
        "localizers": {
            category: {"target": len(target), "control": len(control)}
            for category, (target, control) in localizers.items()
        },
        "analysis": {category: len(samples) for category, samples in analysis_sets.items()},
    }
    save_json(manifest, path)
    return manifest


def extract_hidden_states_for_run(
    config: dict,
    localizers: dict[str, tuple[list[Sample], list[Sample]]],
    analysis_sets: dict[str, list[Sample]],
    hidden_dir: str | Path,
    *,
    random_init: bool = False,
) -> None:
    model, tokenizer = load_model_and_tokenizer(
        config["model"]["name"],
        dtype=config["model"]["dtype"],
        random_init=random_init,
        loader=config["model"].get("loader"),
        attn_implementation=config["model"].get("attn_implementation"),
    )
    batch_size = config["model"]["batch_size"]
    max_seq_length = config["model"]["max_seq_length"]
    pooling = config["model"].get("pooling", "last_token")
    for category in CATEGORIES:
        if category in localizers:
            target, control = localizers[category]
            extract_dataset(model, tokenizer, target, hidden_dir, f"{category}_target", batch_size, max_seq_length, pooling)
            extract_dataset(model, tokenizer, control, hidden_dir, f"{category}_control", batch_size, max_seq_length, pooling)
        if category in analysis_sets:
            extract_dataset(model, tokenizer, analysis_sets[category], hidden_dir, category, batch_size, max_seq_length, pooling)
