from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import numpy as np

from brainlike_eval.config import output_dirs, run_tag
from brainlike_eval.data.loaders import CATEGORIES
from brainlike_eval.io import ensure_dir, save_json
from brainlike_eval.models.hidden_states import load_named_arrays
from brainlike_eval.phases.extraction import extract_hidden_states_for_run, prepare_data, write_data_manifest


LOGGER = logging.getLogger(__name__)


def load_localizer_arrays(hidden_dir: Path) -> dict[str, np.ndarray]:
    names = [f"{category}_{suffix}" for category in CATEGORIES for suffix in ("target", "control")]
    return load_named_arrays(hidden_dir, names)


def load_analysis_arrays(hidden_dir: Path) -> dict[str, np.ndarray]:
    return load_named_arrays(hidden_dir, CATEGORIES)


def extract_hidden_state_cache(
    config: dict,
    *,
    debug: bool = False,
    random_init: bool = False,
) -> dict:
    """Prepare stimuli and write the hidden-state cache used by validation."""

    tag = run_tag(config, debug=debug, random_init=random_init)
    dirs = output_dirs(config, tag)
    for path in dirs.values():
        ensure_dir(path)

    manifest = {
        "run_tag": tag,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config_path": config.get("_config_path"),
        "model": config["model"]["name"],
        "debug": debug,
        "random_init": random_init,
        "workflow": "hidden-states",
    }
    save_json(manifest, dirs["results"] / "manifest.json")

    LOGGER.info("preparing localizer and analysis stimuli")
    localizers, analysis_sets = prepare_data(config, debug=debug)
    write_data_manifest(localizers, analysis_sets, dirs["results"] / "data_manifest.json")

    LOGGER.info("extracting hidden states")
    extract_hidden_states_for_run(config, localizers, analysis_sets, dirs["hidden_states"], random_init=random_init)
    return {
        "manifest": manifest,
        "hidden_states_dir": str(dirs["hidden_states"]),
        "results_dir": str(dirs["results"]),
    }
