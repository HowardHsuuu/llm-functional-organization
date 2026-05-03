from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

import yaml


def deep_update(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        elif key != "extends":
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path) -> dict:
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = data.get("extends")
    if parent:
        parent_path = (path.parent / parent).resolve()
        data = deep_update(load_config(parent_path), data)
    data["_config_path"] = str(path.resolve())
    return data


def model_slug(model_name: str) -> str:
    slug = model_name.split("/")[-1]
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", slug)
    return slug.strip("-")


def run_tag(config: dict, *, debug: bool = False, random_init: bool = False) -> str:
    n = config["data"]["debug_samples"] if debug else config["data"]["samples_per_category"]
    tag = f"{model_slug(config['model']['name'])}_n{n}"
    pooling = config.get("model", {}).get("pooling", "last_token")
    if pooling != "last_token":
        tag += f"_{model_slug(pooling)}"
    tag_suffix = config.get("paths", {}).get("tag_suffix")
    if tag_suffix:
        tag += f"_{model_slug(str(tag_suffix))}"
    if random_init:
        tag += "_random"
    return tag


def output_dirs(config: dict, tag: str) -> dict[str, Path]:
    root = Path(config["paths"]["outputs_dir"])
    return {
        "hidden_states": root / "hidden_states" / tag,
        "results": root / "results" / tag,
        "figures": root / "figures" / tag,
        "logs": root / "logs" / tag,
    }


def phase_list(value: str) -> list[str]:
    if value == "all":
        return ["phase0", "phase1", "phase2", "phase3", "phase4"]
    return [part.strip() for part in value.split(",") if part.strip()]
