"""
D3 Brain-like Evaluation — Full Pipeline Runner

Usage:
    # Debug mode (small model, 50 samples, fast)
    python scripts/run_all.py --debug

    # Full mode (requires GPU with enough VRAM)
    python scripts/run_all.py

    # Skip extraction (reuse cached hidden states)
    python scripts/run_all.py --skip-extraction

    # Specific phase only
    python scripts/run_all.py --phase 1
"""

import os
import sys
import json
import argparse
import numpy as np
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def load_config(config_path: str = None) -> dict:
    """Load YAML config file."""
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
        "model": {
            "name": "meta-llama/Llama-3.2-1B",
            "num_layers": 16,
            "hidden_size": 2048,
            "dtype": "float16",
            "batch_size": 8,
            "max_seq_length": 512,
        },
        "data": {
            "samples_per_category": 500,
            "debug_samples": 50,
            "seed": 42,
            "language": {"alkhamissi_stimuli_path": "data/stimuli/language/"},
        },
        "prompts": {
            "language": 'Read the following sentence: "{text}"',
            "reasoning": (
                "Answer the following question.\n"
                "Question: {question}\n"
                "A) {A}  B) {B}  C) {C}  D) {D}\n"
                "Your answer is:"
            ),
            "emotion": 'Read the following text: "{text}"',
            "tom_tomi": "{story}\nQuestion: {question}\nYour answer is:",
            "tom_social_iqa": (
                "Context: {context}\n"
                "Question: {question}\n"
                "A) {answerA}  B) {answerB}  C) {answerC}\n"
                "Your answer is:"
            ),
        },
        "phase1": {"analysis_layer": -1},
        "phase2": {"top_k": 200, "permutation_n": 1000},
        "phase3": {"top_k_per_category": 500, "normalize": "zscore"},
        "phase4": {"threshold_percentile": 95, "n_random_graphs": 100},
        "paths": {
            "hidden_states_dir": "outputs/hidden_states/",
            "results_dir": "outputs/results/",
            "figures_dir": "outputs/figures/",
        },
    }


def save_results(results: dict, path: str):
    """Save results dict to JSON (converting numpy arrays to lists)."""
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
    parser.add_argument("--debug", action="store_true", help="Debug mode (small model, few samples)")
    parser.add_argument("--skip-extraction", action="store_true", help="Skip hidden state extraction")
    parser.add_argument("--phase", type=int, default=0, help="Run specific phase only (1-4, 0=all)")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML")
    parser.add_argument("--no-permutation", action="store_true", help="Skip permutation tests (faster)")
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    model_short = config["model"]["name"].split("/")[-1]
    n_samples = config["data"]["debug_samples"] if args.debug else config["data"]["samples_per_category"]
    run_tag = f"{model_short}_n{n_samples}"

    hs_dir = os.path.join(config["paths"]["hidden_states_dir"], run_tag)
    results_dir = os.path.join(config["paths"]["results_dir"], run_tag)
    figures_dir = os.path.join(config["paths"]["figures_dir"], run_tag)
    os.makedirs(hs_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    analysis_layer = config["phase1"]["analysis_layer"]

    print("=" * 60)
    print("D3: Brain-like Evaluation of LLM Functional Organization")
    print("=" * 60)
    print(f"Mode: {'DEBUG' if args.debug else 'FULL'}")
    print(f"Model: {config['model']['name']}")
    print()

    # ---------------------------------------------------------------
    # Step 0: Extract hidden states
    # ---------------------------------------------------------------
    if not args.skip_extraction and args.phase in [0, 1]:
        from data.loaders import load_all_data
        from extraction.hidden_states import (
            load_model_and_tokenizer,
            extract_all_categories,
        )

        # Load data
        data = load_all_data(config, debug=args.debug)

        # Load model
        model, tokenizer = load_model_and_tokenizer(
            config["model"]["name"],
            dtype=config["model"]["dtype"],
        )

        # Extract
        extract_all_categories(
            model, tokenizer, data,
            output_dir=hs_dir,
            batch_size=config["model"]["batch_size"],
            max_seq_length=config["model"]["max_seq_length"],
        )

        # Free model memory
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
    from extraction.hidden_states import load_all_hidden_states
    hidden_states = load_all_hidden_states(hs_dir)

    if not hidden_states:
        print("\n[ERROR] No hidden states found. Run extraction first.")
        print(f"  Expected in: {hs_dir}")
        sys.exit(1)

    print(f"\nLoaded {len(hidden_states)} categories:")
    for cat, hs in hidden_states.items():
        print(f"  {cat}: {hs.shape}")

    all_results = {}

    # ---------------------------------------------------------------
    # Phase 1: Representation Geometry
    # ---------------------------------------------------------------
    if args.phase in [0, 1]:
        from analysis.phase1_geometry import run_phase1

        p1_results = run_phase1(
            hidden_states,
            analysis_layer=analysis_layer,
            svd_k=50 if not args.debug else 10,
            n_bootstrap=0 if args.debug else 1000,
        )
        all_results["phase1"] = p1_results
        save_results(p1_results, os.path.join(results_dir, "phase1_geometry.json"))

        # Plots
        try:
            from utils.visualization import (
                plot_compactness,
                plot_pairwise_similarity_matrix,
                plot_layer_evolution,
                plot_tsne,
            )
            categories = list(hidden_states.keys())

            plot_compactness(
                p1_results["compactness"],
                save_path=os.path.join(figures_dir, "step1_compactness.png"),
            )
            plot_pairwise_similarity_matrix(
                p1_results["centroid_diff"], categories,
                title="Centroid Difference Cosine Similarity",
                save_path=os.path.join(figures_dir, "step2a_centroid_diff.png"),
            )
            plot_pairwise_similarity_matrix(
                p1_results["lda_cosines"], categories,
                title="LDA Concept Vector Cosine Similarity",
                save_path=os.path.join(figures_dir, "step2b_lda.png"),
            )
            # Layer evolution — centroid diff
            layer_evo_cd = {}
            for k, v in p1_results["layer_evolution_centroid"].items():
                layer_evo_cd[k] = np.array(v)
            plot_layer_evolution(
                layer_evo_cd,
                title="Layer-wise Evolution (Centroid Diff)",
                ylabel="Cosine Similarity (centroid diff)",
                save_path=os.path.join(figures_dir, "step4a_layer_evolution_centroid.png"),
            )
            # Layer evolution — LDA
            layer_evo_lda = {}
            for k, v in p1_results["layer_evolution_lda"].items():
                layer_evo_lda[k] = np.array(v)
            plot_layer_evolution(
                layer_evo_lda,
                title="Layer-wise Evolution (LDA)",
                ylabel="Cosine Similarity (LDA)",
                save_path=os.path.join(figures_dir, "step4b_layer_evolution_lda.png"),
            )
            # t-SNE
            if "tsne" in p1_results:
                coords = np.array(p1_results["tsne"]["coords"])
                labels = np.array(p1_results["tsne"]["labels"])
                plot_tsne(
                    coords, labels, categories,
                    save_path=os.path.join(figures_dir, "step2d_tsne.png"),
                )
            print(f"\nPhase 1 figures saved to {figures_dir}")
        except ImportError as e:
            print(f"\n[WARNING] Could not generate plots: {e}")

    # ---------------------------------------------------------------
    # Phase 2: Functional Localization
    # ---------------------------------------------------------------
    if args.phase in [0, 2]:
        from analysis.phase2_localization import run_phase2

        p2_results = run_phase2(
            hidden_states,
            analysis_layer=analysis_layer,
            top_k=config["phase2"]["top_k"],
            n_permutations=0 if args.no_permutation else (
                100 if args.debug else config["phase2"]["permutation_n"]
            ),
        )
        all_results["phase2"] = p2_results
        save_results(p2_results, os.path.join(results_dir, "phase2_localization.json"))

    # ---------------------------------------------------------------
    # Phase 3: Functional Connectivity
    # ---------------------------------------------------------------
    if args.phase in [0, 3]:
        from analysis.phase3_connectivity import run_phase3

        # Need neuron sets from Phase 2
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
            hidden_states,
            neuron_sets=neuron_sets,
            analysis_layer=analysis_layer,
            normalize=config["phase3"]["normalize"],
        )

        # Save connectivity matrix separately (can be large)
        W = p3_results.pop("connectivity_matrix")
        np.save(os.path.join(results_dir, "connectivity_matrix.npy"), W)

        all_results["phase3"] = p3_results
        save_results(p3_results, os.path.join(results_dir, "phase3_connectivity.json"))

        # Plot
        try:
            from utils.visualization import plot_connectivity_matrix
            plot_connectivity_matrix(
                W, p3_results["neuron_labels"],
                save_path=os.path.join(figures_dir, "phase3_connectivity.png"),
            )
        except ImportError:
            pass

        # Store W for Phase 4
        all_results["phase3"]["_W"] = W

    # ---------------------------------------------------------------
    # Phase 4: Network Topology
    # ---------------------------------------------------------------
    if args.phase in [0, 4]:
        from analysis.phase4_topology import run_phase4

        # Need connectivity matrix from Phase 3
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

        # Get brain predictions from Phase 1 if available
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
    # Summary
    # ---------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)

    if "phase1" in all_results:
        print(f"\nPhase 1 — Compactness: {all_results['phase1']['compactness']}")
        bp_cd = all_results["phase1"].get("brain_predictions_centroid", {})
        bp_lda = all_results["phase1"].get("brain_predictions_lda", {})
        cd_matches = sum(1 for v in bp_cd.values() if v.get("match"))
        lda_matches = sum(1 for v in bp_lda.values() if v.get("match"))
        total = len(bp_cd) or len(bp_lda)
        if total:
            print(f"Phase 1 — Brain predictions: centroid_diff {cd_matches}/{total}, lda {lda_matches}/{total}")

    if "phase4" in all_results:
        bl = all_results["phase4"].get("brain_likeness", {})
        print(f"\nPhase 4 — Brain-likeness composite: {bl.get('composite_score', 'N/A')}")

    print(f"\nResults saved to: {results_dir}")
    print(f"Figures saved to: {figures_dir}")


if __name__ == "__main__":
    main()