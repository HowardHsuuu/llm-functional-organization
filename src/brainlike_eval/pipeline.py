from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import numpy as np

from brainlike_eval.config import output_dirs, run_tag
from brainlike_eval.data.loaders import CATEGORIES
from brainlike_eval.evaluation import texts_from_config
from brainlike_eval.io import ensure_dir, load_json, save_json
from brainlike_eval.models.hidden_states import load_model_and_tokenizer, load_named_arrays
from brainlike_eval.phases.causal import run_causal_suite
from brainlike_eval.phases.connectivity import run_connectivity
from brainlike_eval.phases.geometry import run_geometry
from brainlike_eval.phases.localization import run_localization
from brainlike_eval.phases.phase0 import extract_hidden_states_for_run, prepare_data, write_data_manifest
from brainlike_eval.phases.rsa import run_domain_rsa
from brainlike_eval.phases.substrates import build_validated_substrates, run_validated_geometry, save_validated_geometry
from brainlike_eval.phases.topology import run_topology


LOGGER = logging.getLogger(__name__)


def load_localizer_arrays(hidden_dir: Path) -> dict[str, np.ndarray]:
    names = [f"{category}_{suffix}" for category in CATEGORIES for suffix in ("target", "control")]
    return load_named_arrays(hidden_dir, names)


def load_analysis_arrays(hidden_dir: Path) -> dict[str, np.ndarray]:
    return load_named_arrays(hidden_dir, CATEGORIES)


def run_pipeline(
    config: dict,
    *,
    phases: list[str],
    debug: bool = False,
    skip_extraction: bool = False,
    random_init: bool = False,
    phase4_localizer_methods: list[str] | None = None,
) -> dict:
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
        "phases": phases,
    }
    save_json(manifest, dirs["results"] / "manifest.json")

    if "phase0" in phases:
        LOGGER.info("phase0: preparing data")
        localizers, analysis_sets = prepare_data(config, debug=debug)
        write_data_manifest(localizers, analysis_sets, dirs["results"] / "phase0_data.json")
        if not skip_extraction:
            LOGGER.info("phase0: extracting hidden states")
            extract_hidden_states_for_run(config, localizers, analysis_sets, dirs["hidden_states"], random_init=random_init)

    localizer_hs = load_localizer_arrays(dirs["hidden_states"])
    analysis_hs = load_analysis_arrays(dirs["hidden_states"])
    if not localizer_hs and not analysis_hs:
        raise FileNotFoundError(f"No hidden states found in {dirs['hidden_states']}")

    results: dict = {"manifest": manifest}
    neuron_sets = None
    if "phase1" in phases:
        LOGGER.info("phase1: localization")
        phase1 = run_localization(
            localizer_hs,
            layer=config["phase1"]["layer"],
            top_k_percent=config["phase1"]["top_k_percent"],
        )
        neuron_sets = phase1["neuron_sets"]
        results["phase1"] = phase1
        save_json(phase1, dirs["results"] / "phase1_localization.json")
        _save_localization_artifacts(phase1, dirs["results"] / "phase1_localization_artifacts.npz")

    if neuron_sets is None:
        path = dirs["results"] / "phase1_localization.json"
        if path.exists():
            import json
            neuron_sets = json.loads(path.read_text(encoding="utf-8"))["neuron_sets"]

    if "phase2" in phases:
        LOGGER.info("phase2: geometry")
        phase2 = run_geometry(analysis_hs, neuron_sets=neuron_sets, layer=config["phase2"]["layer"])
        results["phase2"] = phase2
        save_json(phase2, dirs["results"] / "phase2_geometry.json")

    if "phase3" in phases:
        if not neuron_sets:
            raise RuntimeError("phase3 requires phase1 neuron sets")
        LOGGER.info("phase3: connectivity and topology")
        conn = run_connectivity(
            analysis_hs,
            neuron_sets,
            layer=config["phase3"]["layer"],
            normalize=config["phase3"]["normalize"],
        )
        w = conn.pop("connectivity_matrix")
        np.save(dirs["results"] / "connectivity_matrix.npy", w)
        save_json(conn, dirs["results"] / "phase3_connectivity.json")
        brain_predictions = results.get("phase2", {}).get("brain_predictions_cka")
        topo = run_topology(
            w,
            [tuple(label) for label in conn["neuron_labels"]],
            threshold_percentile=config["phase3"]["threshold_percentile"],
            n_random_graphs=10 if debug else config["phase3"]["n_random_graphs"],
            brain_predictions=brain_predictions,
        )
        save_json(topo, dirs["results"] / "phase3_topology.json")
        results["phase3"] = {"connectivity": conn, "topology": topo}
        rsa_cfg = config["phase3"].get("rsa", {})
        if rsa_cfg.get("enabled", False):
            rsa = run_domain_rsa(
                analysis_hs,
                layer=rsa_cfg.get("layer", config["phase3"]["layer"]),
                n_per_domain=rsa_cfg.get("n_per_domain", 250),
                n_permutations=10 if debug else rsa_cfg.get("n_permutations", 200),
                distance=rsa_cfg.get("distance", "correlation"),
                layerwise=rsa_cfg.get("layerwise", True),
                seed=config["data"]["seed"],
            )
            save_json(rsa, dirs["results"] / "phase3_rsa.json")
            results["phase3"]["rsa"] = rsa

    if "phase4" in phases:
        if not neuron_sets:
            raise RuntimeError("phase4 requires phase1 neuron sets")
        phase4_cfg = config.get("phase4", {})
        if not phase4_cfg.get("enabled", True):
            LOGGER.info("phase4: disabled in config")
            return results
        LOGGER.info("phase4: causal validation")
        model, tokenizer = load_model_and_tokenizer(
            config["model"]["name"],
            dtype=config["model"]["dtype"],
            random_init=random_init,
            output_hidden_states=False,
            loader=config["model"].get("loader"),
            attn_implementation=config["model"].get("attn_implementation"),
        )
        max_eval_samples = phase4_cfg.get("max_eval_samples", 100)
        eval_texts = texts_from_config(config, debug=debug, max_per_domain=max_eval_samples)
        k_values = phase4_cfg.get("k_values", [10, 20, 50, 100, 200])
        n_random = phase4_cfg.get("n_random", 5)
        if debug:
            k_values = k_values[:2]
            n_random = min(n_random, 2)
            eval_texts = {domain: texts[:10] for domain, texts in eval_texts.items()}
        localizer_methods = phase4_localizer_methods or phase4_cfg.get("localizer_methods", ["t_test"])
        results["phase4"] = {}
        experiments = phase4_cfg.get("experiments", ["ablation", "steering"])
        for method in localizer_methods:
            method_neuron_sets = _neuron_sets_for_method(neuron_sets, dirs["results"] / "phase1_localization.json", method)
            method_out = dirs["results"] / ("causal_validation" if method == "t_test" else f"causal_validation_{method}")
            LOGGER.info("phase4: causal validation with %s localizer", method)
            causal = run_causal_suite(
                model,
                tokenizer,
                localizer_hs,
                analysis_hs,
                method_neuron_sets,
                eval_texts,
                method_out,
                experiments=_experiments_for_localizer(experiments, method),
                k_values=k_values,
                n_random=n_random,
                max_length=config["model"]["max_seq_length"],
                batch_size=phase4_cfg.get("batch_size", config["model"]["batch_size"]),
                top_k_percent=config["phase1"]["top_k_percent"],
                alphas=phase4_cfg.get("alphas", [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]),
                seed=config["data"]["seed"],
                localizer_method=method,
            )
            results["phase4"][method] = causal
        del model, tokenizer
        _clear_accelerator()
        validated = build_validated_substrates(dirs["results"], methods=tuple(localizer_methods), write=True)
        results["validated_substrates"] = validated
        validated_geometry = run_validated_geometry(
            analysis_hs,
            validated,
            layer=config.get("phase2", {}).get("layer", -1),
        )
        if validated_geometry:
            save_validated_geometry(validated_geometry, dirs["results"])
            results["validated_geometry"] = validated_geometry

    return results


def _neuron_sets_for_method(current_neuron_sets: dict | None, phase1_path: Path, method: str) -> dict:
    if method == "t_test":
        return current_neuron_sets or {}
    if not phase1_path.exists():
        raise FileNotFoundError(f"Missing phase1 localization file: {phase1_path}")
    phase1 = load_json(phase1_path)
    key = f"{method}_neuron_sets"
    if key not in phase1:
        raise KeyError(f"Phase 1 localization does not contain {key}")
    return phase1[key]


def _experiments_for_localizer(experiments: list[str], method: str) -> list[str]:
    if method.startswith("layer_unit_"):
        return [experiment for experiment in experiments if experiment == "ablation"]
    if method == "t_test":
        return experiments
    mask_dependent = {"ablation", "layer_tracing", "steering", "probe"}
    return [experiment for experiment in experiments if experiment in mask_dependent]

def _save_localization_artifacts(phase1: dict, path: Path) -> None:
    arrays = {}
    for domain, values in phase1.get("t_values", {}).items():
        scores = np.asarray(values, dtype=np.float32)
        arrays[f"{domain}__t_test_scores"] = scores
        arrays[f"{domain}__t_test_mask"] = np.asarray(phase1.get("neuron_sets", {}).get(domain, []), dtype=np.int32)
        arrays[f"{domain}__signed_t_test_mask"] = np.asarray(
            phase1.get("signed_t_test_neuron_sets", {}).get(domain, []),
            dtype=np.int32,
        )
    for domain, values in phase1.get("dim_values", {}).items():
        scores = np.asarray(values, dtype=np.float32)
        arrays[f"{domain}__dim_scores"] = scores
        arrays[f"{domain}__dim_mask"] = np.asarray(phase1.get("dim_neuron_sets", {}).get(domain, []), dtype=np.int32)
    if arrays:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)


def _clear_accelerator() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass
