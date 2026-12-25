"""Explicit downloads of pinned research materials. Reading a corpus never uses the network."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from importlib.resources import files
from pathlib import Path

_INDEX = json.loads(files("funcorg").joinpath("sources.json").read_text(encoding="utf-8"))
_HASHES = _INDEX["sha256"]
_TASKS = _INDEX["tasks"]
_DOMAINS = {
    "Lan": "language",
    "MD": "multiple_demand",
    "ToM": "theory_of_mind",
    "phys": "physical_reasoning",
}
_JAM = "jam/dataset/"
_COLLECTIONS = {
    "langloc": tuple(k for k in _HASHES if k.startswith(_JAM + "localizer/langloc/")),
    "pain": tuple(k for k in _HASHES if k.startswith(_JAM + "localizer/pain-tom/")),
    "tomloc": ("tom.zip",),
    "bigtom": ("bt/data/bigtom/bigtom.csv",),
    "envent": ("crowd.zip",),
    "blimp": tuple(k for k in _HASHES if k.startswith("blimp/data/distractor_agreement_")),
    **{
        "blimp_" + Path(k).stem: (k,)
        for k in _HASHES
        if k.startswith("blimp/data/") and "distractor_agreement_" not in k
    },
    **{Path(k).stem: (k,) for k in _HASHES if k.startswith("benchmarks/")},
    "envent_validation": ("crowd.zip",),
    "math_difficulty": (_JAM + "benchmarks/MATH/test.jsonl",),
    "arithmetic": (),
    "math": (_JAM + "benchmarks/MATH/test.jsonl",),
    "tomi": (_JAM + "benchmarks/ToMi/ToMi-finalNeuralTOM.csv",),
}
# Localizer source (None for the published arithmetic generator) and paired task.
_RECIPES = {
    "language": ("langloc", "subject_verb_agreement"),
    "multiple_demand": (None, "add_sub_2op_symbolic"),
    "theory_of_mind": ("tomloc", "bigtom"),
}


def modularity_tasks() -> dict[str, str]:
    """Map paired task identifiers to their original domain codes."""
    return {key: spec["domain"] for key, spec in _TASKS.items()}


def _keys(name):
    if name in _TASKS:
        task = _TASKS[name]
        domain = task["domain"]
        return (f"han/config/{domain}/config.json", f"han/data/{domain}/{task['file']}")
    if name in _COLLECTIONS:
        return _COLLECTIONS[name]
    if name in _RECIPES:
        parts = _RECIPES[name]
    elif name == "modularity":
        parts = _TASKS
    else:
        raise ValueError(f"Unknown dataset {name!r}. Run funcorg-data --list.")
    return tuple(dict.fromkeys(k for part in parts if part for k in _keys(part)))


def _url(key):
    if key in _INDEX["archives"]:
        return _INDEX["archives"][key]
    source, path = key.split("/", 1)
    repo = _INDEX["repositories"][source]
    return f"https://raw.githubusercontent.com/{repo['repo']}/{repo['revision']}/{path}"


def provenance(name):
    return {k: {"url": _url(k), "sha256": _HASHES[k]} for k in _keys(name)}


def _verify(path, key):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 256), b""):
            digest.update(chunk)
    if digest.hexdigest() != _HASHES[key]:
        raise ValueError(
            f"SHA-256 mismatch for {key}. Check the source or use a fresh data directory."
        )


def _fetch(key, staged):
    request = urllib.request.Request(
        _url(key), headers={"User-Agent": "FuncOrg/0.5 (research data downloader)"}
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=60) as response, staged.open("wb") as out:
                staged.chmod(0o600)
                shutil.copyfileobj(response, out)
            return
        except (HTTPException, OSError) as exc:
            if attempt == 2:
                raise OSError(f"Download failed for {key} from {_url(key)} ({exc})") from exc
            time.sleep(2**attempt)


def _asset(key, root, *, fetch, request):
    path = root / key
    if path.exists():
        _verify(path, key)
        return path
    if not fetch:
        raise FileNotFoundError(
            f"Missing {key} in {root}. Run funcorg-data {request} --data-dir '{root}' first."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep incomplete and unverified bytes out of the cache, even on interruption.
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / "download"
        _fetch(key, staged)
        _verify(staged, key)
        staged.replace(path)
    return path


def _directory(data_dir):
    return Path(data_dir or os.environ.get("FUNCORG_DATA") or "~/.cache/funcorg").expanduser()


def _resolve(names, data_dir, fetch):
    if not names:
        raise ValueError("Choose at least one dataset. Run funcorg-data --list.")
    root = _directory(data_dir)
    requests = {key: name for name in names for key in _keys(name)}

    def resolve(key):
        return _asset(key, root, fetch=fetch, request=requests[key])

    if not fetch:
        return tuple(map(resolve, requests))
    with ThreadPoolExecutor(max_workers=4) as pool:
        return tuple(pool.map(resolve, requests))


def cached(name, data_dir=None):
    return _resolve((name,), data_dir, False)


def download_corpora(*names: str, data_dir=None) -> tuple[Path, ...]:
    """Cache selected sources or presets and verify SHA-256 before reuse."""
    return _resolve(names, data_dir, True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="Preset or catalog identifiers")
    parser.add_argument("--list", action="store_true", help="List available sources and exit")
    parser.add_argument("--domain", help="Filter --list by domain, e.g. language")
    parser.add_argument("--data-dir", help="Defaults to FUNCORG_DATA or ~/.cache/funcorg")
    parser.add_argument("--verify", action="store_true", help="Check cached files offline")
    args = parser.parse_args()
    if args.list:
        from .catalog import catalog

        try:
            entries = catalog(args.domain)
        except ValueError as exc:
            parser.error(str(exc))
        if args.domain is None:
            print("Presets   ", *_RECIPES)
        print(f"{'DATASET':<40} {'DOMAIN':<20} FORMATS")
        for name, info in entries.items():
            print(f"{name:<40} {info['domain']:<20} {', '.join(info['formats'])}")
        return
    if args.domain:
        parser.error("Use --domain with --list")
    try:
        paths = _resolve(args.names, args.data_dir, not args.verify)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Verified {len(paths)} files in {_directory(args.data_dir)}")
