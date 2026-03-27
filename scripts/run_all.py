"""
D3: Brain-like Evaluation of LLM Functional Organization

Two-stage pipeline:
  Stage A: Extract localizer hidden states (target + control per category)
  Stage B: Extract analysis hidden states (original task stimuli)
  Phase 2: Contrast localization (Welch's t-test on localizer data)
  Phase 1: Representation geometry (on analysis data)
  Phase 3: Functional connectivity (on analysis data, restricted to Phase 2 dims)
  Phase 4: Network topology and brain-likeness score
"""

import os
import sys
import json
import argparse
import numpy as np
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def load_config(config_path: str = None) -> dict:
    if config_path is None:
        config_path = project_root / "configs" / "config.yaml"
    try:
        import yaml
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    except ImportError:
        print("[WARNING] PyYAML not installed. Using default config.")
        return get_default_config()


def get_default_config() -> dict:
    """Fallback config when YAML is not available."""
    return {
        "model": {"name": "meta-llama/Llama-3.2-1B", "num_layers": 16, "hidden_size": 2048, "dtype": "float16", "batch_size": 8, "max_seq_length": 512},
        "data": {"samples_per_category": 500, "debug_samples": 50, "seed": 42, "language": {"alkhamissi_stimuli_path": "data/stimuli/language/"}},
        "prompts": {
            "language": 'Read the following sentence: "{text}"',
            "reasoning": "Answer the following question.\nQuestion: {question}\nA) {A}  B) {B}  C) {C}  D) {D}\nYour answer is:",
            "emotion": 'Read the following text: "{text}"',
            "tom_tomi": "{story}\nQuestion: {question}\nYour answer is:",
            "tom_social_iqa": "Context: {context}\nQuestion: {question}\nA) {answerA}  B) {answerB}  C) {answerC}\nYour answer is:",
        },
        "phase1": {"analysis_layer": -1},
        "phase2": {"top_k_percent": 1.0},
        "phase3": {"top_k_per_category": 500, "normalize": "zscore"},
        "phase4": {"threshold_percentile": 95, "n_random_graphs": 100},
        "paths": {"hidden_states_dir": "outputs/hidden_states/", "results_dir": "outputs/results/", "figures_dir": "outputs/figures/"},
    }


def save_results(results: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, tuple):
            return str(obj)
        if isinstance(obj, set):
            return list(obj)
        return obj

    def deep_convert(d):
        if isinstance(d, dict):
            return {str(k): deep_convert(v) for k, v in d.items()}
        if isinstance(d, list):
            return [deep_convert(v) for v in d]
        return convert(d)

    with open(path, "w") as f:
        json.dump(deep_convert(results), f, indent=2)
    print(f"Results saved: {path}")


def main():
    parser = argparse.ArgumentParser(description="D3 Brain-like Evaluation Pipeline")
    parser.add_argument("--debug", action="store_true", help="Debug mode (few samples)")
    parser.add_argument("--skip-extraction", action="store_true", help="Skip hidden state extraction")
    parser.add_argument("--phase", type=int, default=0, help="Run specific phase (1-4, 0=all)")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--no-permutation", action="store_true", help="Skip permutation tests")
    parser.add_argument("--random-init", action="store_true", help="Use randomly initialized model (baseline)")
    args = parser.parse_args()

    config = load_config(args.config)

    model_short = config["model"]["name"].split("/")[-1]
    n_samples = config["data"]["debug_samples"] if args.debug else config["data"]["samples_per_category"]
    run_tag = f"{model_short}_n{n_samples}"
    if args.random_init:
        run_tag += "_random"

    hs_dir = os.path.join(config["paths"]["hidden_states_dir"], run_tag)
    results_dir = os.path.join(config["paths"]["results_dir"], run_tag)
    figures_dir = os.path.join(config["paths"]["figures_dir"], run_tag)
    os.makedirs(hs_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    analysis_layer = config["phase1"]["analysis_layer"]
    top_k_percent = config.get("phase2", {}).get("top_k_percent", 1.0)

    print("=" * 60)
    print("D3: Brain-like Evaluation of LLM Functional Organization")
    print("=" * 60)
    print(f"Mode: {'DEBUG' if args.debug else 'FULL'}")
    print(f"Model: {config['model']['name']}")
    print()

    # ---------------------------------------------------------------
    # Step 0: Extract hidden states
    # ---------------------------------------------------------------
    if not args.skip_extraction:
        from data.loaders import load_all_localizer_data, load_all_analysis_data
        from extraction.hidden_states import (
            load_model_and_tokenizer,
            extract_and_save,
        )

        model, tokenizer = load_model_and_tokenizer(
            config["model"]["name"],
            dtype=config["model"]["dtype"],
            random_init=args.random_init,
        )

        # Stage A: Localizer data (target + control)
        loc_data = load_all_localizer_data(config, debug=args.debug)
        for cat, (target_samples, control_samples) in loc_data.items():
            extract_and_save(model, tokenizer, target_samples, hs_dir, f"{cat}_target",
                            batch_size=config["model"]["batch_size"], max_seq_length=config["model"]["max_seq_length"])
            extract_and_save(model, tokenizer, control_samples, hs_dir, f"{cat}_control",
                            batch_size=config["model"]["batch_size"], max_seq_length=config["model"]["max_seq_length"])

        # Stage B: Analysis data (original task stimuli)
        analysis_data = load_all_analysis_data(config, debug=args.debug)
        for cat, samples in analysis_data.items():
            extract_and_save(model, tokenizer, samples, hs_dir, cat,
                            batch_size=config["model"]["batch_size"], max_seq_length=config["model"]["max_seq_length"])

        del model, tokenizer
        import gc
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass

    # ---------------------------------------------------------------
    # Load cached hidden states
    # ---------------------------------------------------------------
    from extraction.hidden_states import load_hidden_states

    categories = ["language", "reasoning", "emotion", "tom"]

    # Load localizer hidden states
    localizer_hs = {}
    for cat in categories:
        for suffix in ["target", "control"]:
            key = f"{cat}_{suffix}"
            path = os.path.join(hs_dir, f"{key}_hidden_states.npy")
            if os.path.exists(path):
                localizer_hs[key], _ = load_hidden_states(hs_dir, key)

    # Load analysis hidden states
    analysis_hs = {}
    for cat in categories:
        path = os.path.join(hs_dir, f"{cat}_hidden_states.npy")
        if os.path.exists(path):
            analysis_hs[cat], _ = load_hidden_states(hs_dir, cat)

    if not localizer_hs and not analysis_hs:
        print("\n[ERROR] No hidden states found. Run extraction first.")
        sys.exit(1)

    print(f"\nLocalizer: {len(localizer_hs)} arrays loaded")
    print(f"Analysis: {len(analysis_hs)} arrays loaded")
    for key, hs in {**localizer_hs, **analysis_hs}.items():
        print(f"  {key}: {hs.shape}")

    all_results = {}

    # ---------------------------------------------------------------
    # Phase 2: Contrast-Based Localization (run FIRST)
    # ---------------------------------------------------------------
    if args.phase in [0, 2]:
        from analysis.phase2_localization import run_phase2, run_phase2_per_layer

        p2_results, p2_masks = run_phase2(
            localizer_hs,
            analysis_layer=analysis_layer,
            top_k_percent=top_k_percent,
        )

        # Per-layer localization
        per_layer_results = run_phase2_per_layer(localizer_hs, top_k_percent=top_k_percent)
        p2_results["per_layer"] = per_layer_results

        all_results["phase2"] = p2_results
        save_results(p2_results, os.path.join(results_dir, "phase2_localization.json"))

    # ---------------------------------------------------------------
    # Phase 1: Representation Geometry (on analysis data)
    # ---------------------------------------------------------------
    if args.phase in [0, 1]:
        from analysis.phase1_geometry import run_phase1, run_restricted_geometry

        p1_results = run_phase1(
            analysis_hs,
            analysis_layer=analysis_layer,
            svd_k=50 if not args.debug else 10,
            n_bootstrap=0 if args.debug else 1000,
        )
        all_results["phase1"] = p1_results
        save_results(p1_results, os.path.join(results_dir, "phase1_geometry.json"))

        # Restricted geometry (using Phase 2 masks)
        if "phase2" in all_results:
            neuron_sets = all_results["phase2"]["neuron_sets"]
        else:
            p2_path = os.path.join(results_dir, "phase2_localization.json")
            if os.path.exists(p2_path):
                with open(p2_path, "r") as f:
                    neuron_sets = json.load(f).get("neuron_sets", {})
            else:
                neuron_sets = {}

        if neuron_sets:
            restricted_results = run_restricted_geometry(
                analysis_hs, neuron_sets, analysis_layer=analysis_layer,
            )
            all_results["phase1_restricted"] = restricted_results
            save_results(restricted_results, os.path.join(results_dir, "phase1_restricted.json"))

        try:
            from utils.visualization import (
                plot_compactness,
                plot_pairwise_similarity_matrix,
                plot_layer_evolution,
                plot_tsne,
            )
            cats = list(analysis_hs.keys())

            plot_compactness(
                p1_results["compactness"],
                save_path=os.path.join(figures_dir, "step1_compactness.png"),
            )
            plot_pairwise_similarity_matrix(
                p1_results["centroid_diff"], cats,
                title="Centroid Difference Cosine Similarity",
                save_path=os.path.join(figures_dir, "step2a_centroid_diff.png"),
            )
            plot_pairwise_similarity_matrix(
                p1_results["lda_cosines"], cats,
                title="LDA Concept Vector Cosine Similarity",
                save_path=os.path.join(figures_dir, "step2b_lda.png"),
            )
            for method in ["centroid", "lda"]:
                evo_key = f"layer_evolution_{method}"
                if evo_key in p1_results:
                    layer_evo = {k: np.array(v) for k, v in p1_results[evo_key].items()}
                    plot_layer_evolution(
                        layer_evo,
                        title=f"Layer-wise Evolution ({method})",
                        ylabel=f"Cosine Similarity ({method})",
                        save_path=os.path.join(figures_dir, f"step4_{method}_layer_evolution.png"),
                    )
            if "tsne" in p1_results:
                coords = np.array(p1_results["tsne"]["coords"])
                labels = np.array(p1_results["tsne"]["labels"])
                plot_tsne(coords, labels, cats, save_path=os.path.join(figures_dir, "step2d_tsne.png"))
            print(f"\nPhase 1 figures saved to {figures_dir}")
        except ImportError as e:
            print(f"\n[WARNING] Could not generate plots: {e}")

    # ---------------------------------------------------------------
    # Phase 3: Functional Connectivity (on analysis data)
    # ---------------------------------------------------------------
    if args.phase in [0, 3]:
        from analysis.phase3_connectivity import run_phase3

        if "phase2" not in all_results:
            p2_path = os.path.join(results_dir, "phase2_localization.json")
            if os.path.exists(p2_path):
                with open(p2_path, "r") as f:
                    all_results["phase2"] = json.load(f)
            else:
                print("\n[ERROR] Phase 2 results needed. Run Phase 2 first.")
                sys.exit(1)

        neuron_sets = all_results["phase2"]["neuron_sets"]

        p3_results = run_phase3(
            analysis_hs,
            neuron_sets=neuron_sets,
            analysis_layer=analysis_layer,
            normalize=config["phase3"]["normalize"],
        )

        W = p3_results.pop("connectivity_matrix")
        np.save(os.path.join(results_dir, "connectivity_matrix.npy"), W)

        all_results["phase3"] = p3_results
        save_results(p3_results, os.path.join(results_dir, "phase3_connectivity.json"))

        try:
            from utils.visualization import plot_connectivity_matrix
            plot_connectivity_matrix(
                W, p3_results["neuron_labels"],
                save_path=os.path.join(figures_dir, "phase3_connectivity.png"),
            )
        except ImportError:
            pass

        all_results["phase3"]["_W"] = W

    # ---------------------------------------------------------------
    # Phase 4: Network Topology
    # ---------------------------------------------------------------
    if args.phase in [0, 4]:
        from analysis.phase4_topology import run_phase4

        if "phase3" not in all_results or "_W" not in all_results.get("phase3", {}):
            W_path = os.path.join(results_dir, "connectivity_matrix.npy")
            p3_path = os.path.join(results_dir, "phase3_connectivity.json")
            if os.path.exists(W_path) and os.path.exists(p3_path):
                W = np.load(W_path)
                with open(p3_path, "r") as f:
                    p3_data = json.load(f)
                neuron_labels = [tuple(x) for x in p3_data["neuron_labels"]]
            else:
                print("\n[ERROR] Phase 3 results needed. Run Phase 3 first.")
                sys.exit(1)
        else:
            W = all_results["phase3"]["_W"]
            neuron_labels = all_results["phase3"]["neuron_labels"]
            if isinstance(neuron_labels[0], list):
                neuron_labels = [tuple(x) for x in neuron_labels]

        brain_preds = None
        if "phase1" in all_results:
            brain_preds = all_results["phase1"].get("brain_predictions_lda")

        p4_results = run_phase4(
            W, neuron_labels,
            brain_prediction_result=brain_preds,
            threshold_percentile=config["phase4"]["threshold_percentile"],
            n_random_graphs=10 if args.debug else config["phase4"]["n_random_graphs"],
        )
        all_results["phase4"] = p4_results
        save_results(p4_results, os.path.join(results_dir, "phase4_topology.json"))

        try:
            from utils.visualization import plot_brain_likeness_summary
            plot_brain_likeness_summary(
                p4_results["brain_likeness"],
                save_path=os.path.join(figures_dir, "phase4_brain_likeness.png"),
            )
        except ImportError:
            pass

    # ---------------------------------------------------------------
    # Summary (organized by analysis scale)
    # ---------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)

    # Scale 1: Dimension-level selectivity (Phase 2)
    if "phase2" in all_results:
        print("\n--- Scale 1: Dimension-Level Selectivity (Phase 2) ---")
        for cat in categories:
            n = all_results["phase2"].get(f"{cat}_n_selected", "?")
            t = all_results["phase2"].get(f"{cat}_mean_t", "?")
            if isinstance(t, float):
                print(f"  {cat}: {n} dims, mean t = {t:.3f}")
        iou = all_results["phase2"].get("pairwise_overlap_iou", {})
        if iou:
            max_iou = max(iou.values()) if iou else 0
            print(f"  Max pairwise IoU: {max_iou:.4f} (0 = fully specialized)")
        per_layer = all_results["phase2"].get("per_layer", {})
        if per_layer:
            print("  Per-layer peaks:")
            for cat in categories:
                if cat in per_layer:
                    pl = per_layer[cat]
                    print(f"    {cat}: layer {pl['peak_layer']} (mean t = {pl['peak_mean_t']:.3f})")

    # Scale 2: Representation geometry (Phase 1)
    if "phase1" in all_results:
        print("\n--- Scale 2: Representation Geometry (Phase 1) ---")
        bp_cd = all_results["phase1"].get("brain_predictions_centroid", {})
        bp_lda = all_results["phase1"].get("brain_predictions_lda", {})
        bp_cka = all_results["phase1"].get("brain_predictions_cka", {})
        bp_dp = all_results["phase1"].get("brain_predictions_dprime", {})
        cd_matches = sum(1 for v in bp_cd.values() if v.get("match"))
        lda_matches = sum(1 for v in bp_lda.values() if v.get("match"))
        cka_matches = sum(1 for v in bp_cka.values() if v.get("match"))
        dp_matches = sum(1 for v in bp_dp.values() if v.get("match"))
        total = len(bp_cd) or len(bp_lda) or len(bp_cka)
        if total:
            print(f"  Full dims — centroid {cd_matches}/{total}, LDA(1vAll) {lda_matches}/{total}, CKA {cka_matches}/{total}, LDA(pairwise) {dp_matches}/{total}")
        lda_perm = all_results["phase1"].get("lda_permutation_test", {})
        if lda_perm:
            print(f"  LDA permutation: null = {lda_perm.get('null_mean', '?'):.2f} ± {lda_perm.get('null_std', '?'):.2f}, p = {lda_perm.get('p_value', '?')}")

    if "phase1_restricted" in all_results:
        rr = all_results["phase1_restricted"]
        n_dims = rr.get("n_dims_used", "?")
        bp_cd_r = rr.get("brain_predictions_centroid_restricted", {})
        bp_lda_r = rr.get("brain_predictions_lda_restricted", {})
        cd_r = sum(1 for v in bp_cd_r.values() if v.get("match"))
        lda_r = sum(1 for v in bp_lda_r.values() if v.get("match"))
        total_r = len(bp_cd_r) or len(bp_lda_r)
        if total_r:
            print(f"  Restricted ({n_dims} dims) — centroid_diff {cd_r}/{total_r}, LDA {lda_r}/{total_r}")

    # Scale 3: Network topology (Phase 3/4)
    if "phase4" in all_results:
        print("\n--- Scale 3: Network Topology (Phase 3/4) ---")
        if "phase3" in all_results:
            ratio = all_results["phase3"].get("within_between_ratio")
            if ratio is not None:
                print(f"  Within/between connectivity ratio: {ratio:.2f}")
        bl = all_results["phase4"].get("brain_likeness", {})
        for k in ["specialization", "small_world", "brain_predictions"]:
            if k in bl:
                print(f"  {k}: {bl[k]:.4f}")
        print(f"  Brain-likeness composite: {bl.get('composite_score', 'N/A')}")

    print(f"\nResults saved to: {results_dir}")
    print(f"Figures saved to: {figures_dir}")


if __name__ == "__main__":
    main()