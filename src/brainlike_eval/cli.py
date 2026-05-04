from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from brainlike_eval.config import load_config, output_dirs, phase_list, run_tag
from brainlike_eval.data.loaders import load_analysis_sets, load_localizers
from brainlike_eval.evaluation import texts_from_config
from brainlike_eval.io import load_json, save_json
from brainlike_eval.models.hidden_states import load_model_and_tokenizer
from brainlike_eval.phases.causal import run_causal_suite
from brainlike_eval.phases.directions import run_directional_localization
from brainlike_eval.phases.robustness import (
    cka_permutation_test,
    downsample_scale3,
    iou_chance_baseline,
    metric_comparison,
    scale3_sensitivity,
    split_half_cka,
    topk_sensitivity,
)
from brainlike_eval.phases.substrates import build_validated_substrates, run_validated_geometry, save_validated_geometry
from brainlike_eval.pipeline import run_pipeline
from brainlike_eval.pipeline import load_analysis_arrays, load_localizer_arrays
from brainlike_eval.plotting.paper import generate_aggregate_figures, generate_standard_figures
from brainlike_eval.extensions.components import COMPONENTS, run_component_suite
from brainlike_eval.summary import format_summary, summarize_run


def run_command(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    if args.outputs_dir:
        config["paths"]["outputs_dir"] = args.outputs_dir
    if args.emotion_localizer:
        config["data"]["emotion"]["localizer"] = args.emotion_localizer
    if args.pooling:
        config["model"]["pooling"] = args.pooling
    run_pipeline(
        config,
        phases=phase_list(args.phases),
        debug=args.debug,
        skip_extraction=args.skip_extraction,
        random_init=args.random_init,
        phase4_localizer_methods=_csv(args.phase4_localizers) if args.phase4_localizers else None,
    )


def plot_command(args: argparse.Namespace) -> None:
    written = generate_standard_figures(
        args.results_dir,
        args.figures_dir,
        random_results_dir=args.random_results_dir,
        hidden_states_dir=args.hidden_states_dir,
        random_hidden_states_dir=args.random_hidden_states_dir,
        max_tsne_per_domain=args.max_tsne_per_domain,
        formats=tuple(args.formats.split(",")),
    )
    for path in written:
        logging.info("wrote %s", path)


def plot_aggregate_command(args: argparse.Namespace) -> None:
    written = generate_aggregate_figures(
        args.results_root,
        args.figures_dir,
        pattern=args.pattern,
        model_prefix=args.model_prefix,
        require_dim=args.require_dim,
        p_threshold=args.p_threshold,
        formats=tuple(args.formats.split(",")),
    )
    for path in written:
        logging.info("wrote %s", path)


def causal_command(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    if args.outputs_dir:
        config["paths"]["outputs_dir"] = args.outputs_dir
    tag = args.run_tag or run_tag(config, debug=args.debug, random_init=args.random_init)
    dirs = output_dirs(config, tag)
    hidden_dir = Path(args.hidden_states_dir) if args.hidden_states_dir else dirs["hidden_states"]
    results_dir = Path(args.results_dir) if args.results_dir else dirs["results"]
    localizer_hs = load_localizer_arrays(hidden_dir)
    analysis_hs = load_analysis_arrays(hidden_dir)
    phase1_path = results_dir / "phase1_localization.json"
    if not phase1_path.exists():
        raise FileNotFoundError(f"Missing phase1 localization file: {phase1_path}")
    phase1 = load_json(phase1_path)
    model, tokenizer = load_model_and_tokenizer(
        config["model"]["name"],
        dtype=config["model"]["dtype"],
        random_init=args.random_init,
    )
    phase4_cfg = config.get("phase4", {})
    eval_texts = texts_from_config(
        config,
        debug=args.debug,
        max_per_domain=args.max_eval_samples or phase4_cfg.get("max_eval_samples", 100),
    )
    experiments = _csv(args.experiments) or phase4_cfg.get("experiments", ["ablation", "steering"])
    methods = _csv(args.localizer_methods) if args.localizer_methods else phase4_cfg.get("localizer_methods", ["t_test"])
    for method in methods:
        key = "neuron_sets" if method == "t_test" else f"{method}_neuron_sets"
        if key not in phase1:
            raise KeyError(f"Missing {key} in {phase1_path}")
        out_dir = results_dir / ("causal_validation" if method == "t_test" else f"causal_validation_{method}")
        run_causal_suite(
            model,
            tokenizer,
            localizer_hs,
            analysis_hs,
            phase1[key],
            eval_texts,
            out_dir,
            experiments=_experiments_for_localizer(experiments, method),
            k_values=[int(x) for x in _csv(args.k_values)] if args.k_values else phase4_cfg.get("k_values", [10, 20, 50, 100, 200]),
            n_random=args.n_random if args.n_random is not None else phase4_cfg.get("n_random", 5),
            max_length=config["model"]["max_seq_length"],
            batch_size=args.batch_size or phase4_cfg.get("batch_size", config["model"]["batch_size"]),
            top_k_percent=config["phase1"]["top_k_percent"],
            alphas=[float(x) for x in _csv(args.alphas)] if args.alphas else phase4_cfg.get("alphas", [-2, -1, 0, 1, 2]),
            seed=config["data"]["seed"],
            localizer_method=method,
        )
    validated = build_validated_substrates(results_dir, methods=tuple(methods), write=True)
    geometry = run_validated_geometry(analysis_hs, validated, layer=config.get("phase2", {}).get("layer", -1))
    if geometry:
        save_validated_geometry(geometry, results_dir)


def directions_command(args: argparse.Namespace) -> None:
    localizer_hs = load_localizer_arrays(args.hidden_states_dir)
    result = run_directional_localization(
        localizer_hs,
        layer=args.layer,
        k_percent=args.top_k_percent,
        methods=tuple(_csv(args.methods)),
    )
    results_dir = Path(args.results_dir)
    save_json(result, results_dir / "directional_localization.json")
    _save_direction_arrays(result, results_dir / "directional_localization.npz")


def substrates_command(args: argparse.Namespace) -> None:
    results_dir = Path(args.results_dir)
    validated = build_validated_substrates(
        results_dir,
        methods=tuple(_csv(args.methods)),
        write=True,
    )
    logging.info("wrote %s", results_dir / "validated_substrates.json")
    if args.hidden_states_dir:
        analysis_hs = load_analysis_arrays(Path(args.hidden_states_dir))
        geometry = run_validated_geometry(analysis_hs, validated, layer=args.layer)
        save_validated_geometry(geometry, results_dir)
        logging.info("wrote validated geometry under %s", results_dir / "validated_geometry")


def robustness_command(args: argparse.Namespace) -> None:
    localizer_hs = load_localizer_arrays(args.hidden_states_dir)
    analysis_hs = load_analysis_arrays(args.hidden_states_dir)
    results_dir = Path(args.results_dir)
    out_dir = results_dir / "robustness"
    out_dir.mkdir(parents=True, exist_ok=True)
    experiments = set(_csv(args.experiments) or ["split_half", "permutation", "iou", "topk", "scale3", "downsample", "metrics"])
    phase1_path = results_dir / "phase1_localization.json"
    neuron_sets = load_json(phase1_path)["neuron_sets"] if phase1_path.exists() else {}
    if "split_half" in experiments:
        save_json(split_half_cka(analysis_hs), out_dir / "split_half_cka.json")
    if "permutation" in experiments:
        save_json(
            cka_permutation_test(analysis_hs, n_permutations=args.n_permutations),
            out_dir / "cka_permutation_test.json",
        )
    if "iou" in experiments:
        width = next(iter(analysis_hs.values())).shape[2] if analysis_hs else args.hidden_size
        save_json(iou_chance_baseline(width, args.top_k_percent), out_dir / "iou_chance_baseline.json")
    if "topk" in experiments and localizer_hs and analysis_hs:
        save_json(
            topk_sensitivity(localizer_hs, analysis_hs, top_k_percents=[float(x) for x in _csv(args.topk_grid)]),
            out_dir / "topk_sensitivity.json",
        )
    if "scale3" in experiments and analysis_hs and neuron_sets:
        save_json(scale3_sensitivity(analysis_hs, neuron_sets), out_dir / "scale3_sensitivity.json")
    if "downsample" in experiments and analysis_hs and neuron_sets:
        save_json(downsample_scale3(analysis_hs, neuron_sets, n_per_domain=args.downsample_n), out_dir / "downsample_scale3.json")
    if "metrics" in experiments and analysis_hs:
        save_json(metric_comparison(analysis_hs), out_dir / "metric_comparison.json")


def components_command(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    if args.outputs_dir:
        config["paths"]["outputs_dir"] = args.outputs_dir
    model, tokenizer = load_model_and_tokenizer(
        config["model"]["name"],
        dtype=config["model"]["dtype"],
        random_init=args.random_init,
    )
    localizers = load_localizers(config, debug=args.debug)
    analysis_sets = load_analysis_sets(config, debug=args.debug)
    localizer_texts = {
        domain: {
            "target": [sample.text for sample in target],
            "control": [sample.text for sample in control],
        }
        for domain, (target, control) in localizers.items()
    }
    eval_texts = {
        domain: [sample.text for sample in samples[:args.max_eval_samples]]
        for domain, samples in analysis_sets.items()
    }
    tag = run_tag(config, debug=args.debug, random_init=args.random_init)
    default_out = output_dirs(config, tag)["results"] / "component_localization"
    run_component_suite(
        model,
        tokenizer,
        localizer_texts,
        eval_texts,
        args.results_dir or default_out,
        components=_csv(args.components) or COMPONENTS,
        k_percents=[float(x) for x in _csv(args.k_percents)],
        n_random=args.n_random,
        batch_size=args.batch_size or config["model"]["batch_size"],
        max_seq_length=config["model"]["max_seq_length"],
        run_ablation=not args.skip_ablation,
    )


def summarize_command(args: argparse.Namespace) -> None:
    summary = summarize_run(args.results_dir)
    if args.json:
        save_json(summary, args.json)
    print(format_summary(summary))


def _csv(value: str | None) -> list[str]:
    if not value:
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def _save_direction_arrays(result: dict, path: Path) -> None:
    arrays = {}
    layer = int(result.get("layer", -1))
    for domain, payload in result.get("domains", {}).items():
        dim = payload.get("dim_select", {}).get("neuron_set")
        if dim is not None:
            arrays[f"{domain}__dim_select__layer{layer}"] = np.asarray(dim, dtype=np.int32)
        for method in ("mean_diff", "leace"):
            directions = payload.get(method, {}).get("directions", {})
            for layer_key, vector in directions.items():
                arrays[f"{domain}__{method}__layer{layer_key}"] = np.asarray(vector, dtype=np.float32)
    if arrays:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)


def _experiments_for_localizer(experiments: list[str], method: str) -> list[str]:
    if method == "t_test":
        return experiments
    mask_dependent = {"ablation", "layer_tracing", "steering", "probe"}
    return [experiment for experiment in experiments if experiment in mask_dependent]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="brainlike-eval")
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run")
    run.add_argument("--config", default="configs/default.yaml")
    run.add_argument("--phases", default="all")
    run.add_argument("--debug", action="store_true")
    run.add_argument("--skip-extraction", action="store_true")
    run.add_argument("--random-init", action="store_true")
    run.add_argument("--outputs-dir", default=None)
    run.add_argument("--emotion-localizer", choices=["envent_appraisal", "goemotions"], default=None)
    run.add_argument("--pooling", choices=["last_token", "mean"], default=None)
    run.add_argument("--phase4-localizers", default=None)
    run.set_defaults(func=run_command)

    plot = sub.add_parser("plot")
    plot.add_argument("--results-dir", required=True)
    plot.add_argument("--figures-dir", required=True)
    plot.add_argument("--random-results-dir", default=None)
    plot.add_argument("--hidden-states-dir", default=None)
    plot.add_argument("--random-hidden-states-dir", default=None)
    plot.add_argument("--max-tsne-per-domain", type=int, default=250)
    plot.add_argument("--formats", default="png,pdf")
    plot.set_defaults(func=plot_command)

    plot_agg = sub.add_parser("plot-aggregate")
    plot_agg.add_argument("--results-root", required=True)
    plot_agg.add_argument("--figures-dir", required=True)
    plot_agg.add_argument("--pattern", default="*_n500_prontoqa_bigtom")
    plot_agg.add_argument("--model-prefix", default=None)
    plot_agg.add_argument("--require-dim", action="store_true")
    plot_agg.add_argument("--p-threshold", type=float, default=0.001)
    plot_agg.add_argument("--formats", default="png,pdf")
    plot_agg.set_defaults(func=plot_aggregate_command)

    causal = sub.add_parser("causal")
    causal.add_argument("--config", default="configs/default.yaml")
    causal.add_argument("--run-tag", default=None)
    causal.add_argument("--hidden-states-dir", default=None)
    causal.add_argument("--results-dir", default=None)
    causal.add_argument("--outputs-dir", default=None)
    causal.add_argument("--experiments", default=None)
    causal.add_argument("--k-values", default=None)
    causal.add_argument("--alphas", default=None)
    causal.add_argument("--localizer-methods", default=None)
    causal.add_argument("--n-random", type=int, default=None)
    causal.add_argument("--max-eval-samples", type=int, default=None)
    causal.add_argument("--batch-size", type=int, default=None)
    causal.add_argument("--debug", action="store_true")
    causal.add_argument("--random-init", action="store_true")
    causal.set_defaults(func=causal_command)

    directions = sub.add_parser("directions")
    directions.add_argument("--hidden-states-dir", required=True)
    directions.add_argument("--results-dir", required=True)
    directions.add_argument("--layer", type=int, default=-1)
    directions.add_argument("--top-k-percent", type=float, default=1.0)
    directions.add_argument("--methods", default="dim,mean_diff,leace")
    directions.set_defaults(func=directions_command)

    substrates = sub.add_parser("substrates")
    substrates.add_argument("--results-dir", required=True)
    substrates.add_argument("--hidden-states-dir", default=None)
    substrates.add_argument("--methods", default="t_test,dim")
    substrates.add_argument("--layer", type=int, default=-1)
    substrates.set_defaults(func=substrates_command)

    robust = sub.add_parser("robustness")
    robust.add_argument("--hidden-states-dir", required=True)
    robust.add_argument("--results-dir", required=True)
    robust.add_argument("--experiments", default=None)
    robust.add_argument("--n-permutations", type=int, default=200)
    robust.add_argument("--top-k-percent", type=float, default=1.0)
    robust.add_argument("--topk-grid", default="0.5,1,2,5,10")
    robust.add_argument("--downsample-n", type=int, default=240)
    robust.add_argument("--hidden-size", type=int, default=4096)
    robust.set_defaults(func=robustness_command)

    components = sub.add_parser("components")
    components.add_argument("--config", default="configs/default.yaml")
    components.add_argument("--results-dir", default=None)
    components.add_argument("--outputs-dir", default=None)
    components.add_argument("--components", default="residual,attention_head,attention_output,mlp_gate,mlp_intermediate")
    components.add_argument("--k-percents", default="1.0,5.0,10.0")
    components.add_argument("--n-random", type=int, default=5)
    components.add_argument("--max-eval-samples", type=int, default=100)
    components.add_argument("--batch-size", type=int, default=None)
    components.add_argument("--debug", action="store_true")
    components.add_argument("--random-init", action="store_true")
    components.add_argument("--skip-ablation", action="store_true")
    components.set_defaults(func=components_command)

    summarize = sub.add_parser("summarize")
    summarize.add_argument("--results-dir", required=True)
    summarize.add_argument("--json", default=None)
    summarize.set_defaults(func=summarize_command)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level.upper()), format="%(levelname)s %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
