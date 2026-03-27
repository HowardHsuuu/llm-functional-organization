"""
D3: Brain-like Evaluation of LLM Functional Organization

Final pipeline. Only computes results that appear in the paper.

Main results (per model):
  - Phase 2: Contrast localization (t-values, IoU, per-layer peaks)
  - Phase 1: CKA brain predictions (full + restricted), compactness, t-SNE
  - Phase 1: CKA layer evolution
  - Phase 3/4: Connectivity, topology, brain-likeness

Supplementary (run once with --supplementary):
  - LDA one-vs-all + permutation test (demonstrates artifact)
  - Centroid difference (demonstrates format confound)
"""

import os
import sys
import json
import argparse
import numpy as np
from pathlib import Path
from itertools import combinations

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
        return default_config()


def default_config():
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


def save_results(results, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    def convert(obj):
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, np.bool_): return bool(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, tuple): return str(obj)
        if isinstance(obj, set): return list(obj)
        return obj

    def deep_convert(d):
        if isinstance(d, dict): return {str(k): deep_convert(v) for k, v in d.items()}
        if isinstance(d, list): return [deep_convert(v) for v in d]
        return convert(d)

    with open(path, "w") as f:
        json.dump(deep_convert(results), f, indent=2)
    print(f"Results saved: {path}")


def main():
    parser = argparse.ArgumentParser(description="D3 Brain-like Evaluation Pipeline")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--skip-extraction", action="store_true")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--random-init", action="store_true", help="Random baseline")
    parser.add_argument("--supplementary", action="store_true", help="Run supplementary analyses")
    parser.add_argument("--top-k", type=float, default=None, help="Override top_k_percent (for sensitivity sweep)")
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
    top_k_percent = args.top_k if args.top_k is not None else config.get("phase2", {}).get("top_k_percent", 1.0)

    print("=" * 60)
    print("D3: Brain-like Evaluation of LLM Functional Organization")
    print("=" * 60)
    print(f"Mode: {'DEBUG' if args.debug else 'FULL'}")
    print(f"Model: {config['model']['name']}")
    if args.random_init:
        print("** RANDOM BASELINE **")
    print()

    # ---------------------------------------------------------------
    # Extraction
    # ---------------------------------------------------------------
    if not args.skip_extraction:
        from data.loaders import load_all_localizer_data, load_all_analysis_data
        from extraction.hidden_states import load_model_and_tokenizer, extract_and_save

        model, tokenizer = load_model_and_tokenizer(
            config["model"]["name"], dtype=config["model"]["dtype"],
            random_init=args.random_init,
        )

        loc_data = load_all_localizer_data(config, debug=args.debug)
        for cat, (target, control) in loc_data.items():
            extract_and_save(model, tokenizer, target, hs_dir, f"{cat}_target",
                            batch_size=config["model"]["batch_size"], max_seq_length=config["model"]["max_seq_length"])
            extract_and_save(model, tokenizer, control, hs_dir, f"{cat}_control",
                            batch_size=config["model"]["batch_size"], max_seq_length=config["model"]["max_seq_length"])

        analysis_data = load_all_analysis_data(config, debug=args.debug)
        for cat, samples in analysis_data.items():
            extract_and_save(model, tokenizer, samples, hs_dir, cat,
                            batch_size=config["model"]["batch_size"], max_seq_length=config["model"]["max_seq_length"])

        del model, tokenizer
        import gc; gc.collect()
        try:
            import torch; torch.cuda.empty_cache()
        except Exception:
            pass

    # ---------------------------------------------------------------
    # Load hidden states
    # ---------------------------------------------------------------
    from extraction.hidden_states import load_hidden_states
    categories = ["language", "reasoning", "emotion", "tom"]

    localizer_hs = {}
    for cat in categories:
        for suffix in ["target", "control"]:
            key = f"{cat}_{suffix}"
            path = os.path.join(hs_dir, f"{key}_hidden_states.npy")
            if os.path.exists(path):
                localizer_hs[key], _ = load_hidden_states(hs_dir, key)

    analysis_hs = {}
    for cat in categories:
        path = os.path.join(hs_dir, f"{cat}_hidden_states.npy")
        if os.path.exists(path):
            analysis_hs[cat], _ = load_hidden_states(hs_dir, cat)

    if not localizer_hs and not analysis_hs:
        print("\n[ERROR] No hidden states found. Run extraction first.")
        sys.exit(1)

    print(f"\nLocalizer: {len(localizer_hs)} arrays, Analysis: {len(analysis_hs)} arrays")

    all_results = {}

    # ===============================================================
    # PHASE 2: Contrast-Based Localization
    # ===============================================================
    from analysis.phase2_localization import run_phase2, run_phase2_per_layer

    p2_results, p2_masks = run_phase2(localizer_hs, analysis_layer=analysis_layer, top_k_percent=top_k_percent)
    per_layer = run_phase2_per_layer(localizer_hs, top_k_percent=top_k_percent)
    p2_results["per_layer"] = per_layer
    all_results["phase2"] = p2_results
    save_results(p2_results, os.path.join(results_dir, "phase2_localization.json"))

    # ===============================================================
    # PHASE 1: Representation Geometry (CKA-focused)
    # ===============================================================
    from analysis.phase1_geometry import (
        compute_all_compactness,
        compute_pairwise_cka, evaluate_brain_predictions_cka,
        compute_layer_evolution,
        compute_tsne,
        run_restricted_geometry,
    )

    p1_results = {}

    # Compactness
    print("\n" + "=" * 60)
    print("Phase 1: Representation Geometry")
    print("=" * 60)

    print("\n--- Compactness ---")
    compactness = compute_all_compactness(analysis_hs, layer=analysis_layer)
    for cat, val in compactness.items():
        print(f"  {cat}: {val:.4f}")
    p1_results["compactness"] = compactness

    # CKA brain predictions (main metric)
    print("\n--- Pairwise CKA ---")
    cka = compute_pairwise_cka(analysis_hs, layer=analysis_layer)
    for pair, val in cka.items():
        print(f"  {pair[0]} vs {pair[1]}: CKA = {val:.4f}")
    p1_results["pairwise_cka"] = {str(k): v for k, v in cka.items()}

    brain_cka = evaluate_brain_predictions_cka(cka)
    cka_matches = sum(1 for v in brain_cka.values() if v.get("match"))
    print(f"  -> {cka_matches}/{len(brain_cka)} matched")
    p1_results["brain_predictions_cka"] = brain_cka

    # CKA layer evolution
    print("\n--- CKA Layer Evolution ---")
    cka_evo = compute_layer_evolution(analysis_hs, method="cka")
    for pair, curve in cka_evo.items():
        min_layer = np.argmin(curve)
        print(f"  {pair[0]} vs {pair[1]}: min CKA at layer {min_layer} ({curve[min_layer]:.4f})")
    p1_results["layer_evolution_cka"] = {str(k): v.tolist() for k, v in cka_evo.items()}

    # Contrast centroid cosines (localizer target - control)
    print("\n--- Contrast Centroid Cosines ---")
    contrast_vectors = {}
    for cat in categories:
        t_key = f"{cat}_target"
        c_key = f"{cat}_control"
        if t_key in localizer_hs and c_key in localizer_hs:
            t_mean = localizer_hs[t_key][:, analysis_layer, :].mean(axis=0)
            c_mean = localizer_hs[c_key][:, analysis_layer, :].mean(axis=0)
            contrast_vectors[cat] = t_mean - c_mean

    from analysis.phase1_geometry import evaluate_brain_predictions
    contrast_cosines = {}
    for i, j in combinations(categories, 2):
        if i in contrast_vectors and j in contrast_vectors:
            vi, vj = contrast_vectors[i], contrast_vectors[j]
            cos = float(np.dot(vi, vj) / (np.linalg.norm(vi) * np.linalg.norm(vj) + 1e-10))
            contrast_cosines[(i, j)] = cos
            print(f"  {i} vs {j}: cos = {cos:.4f}")

    contrast_eval = evaluate_brain_predictions(contrast_cosines, method_name="contrast_centroid")
    cc_matches = sum(1 for v in contrast_eval.values() if v.get("match"))
    print(f"  -> {cc_matches}/{len(contrast_eval)} matched")
    p1_results["contrast_centroid_cosines"] = {str(k): v for k, v in contrast_cosines.items()}
    p1_results["brain_predictions_contrast_centroid"] = contrast_eval

    # t-SNE
    print("\n--- t-SNE ---")
    try:
        coords, labels, cats = compute_tsne(analysis_hs, layer=analysis_layer)
        p1_results["tsne"] = {"coords": coords.tolist(), "labels": labels.tolist()}
        print(f"  Computed: {coords.shape}")
    except ImportError:
        print("  sklearn not installed, skipping")

    # Restricted geometry (Phase 2 dims only)
    neuron_sets = p2_results["neuron_sets"]
    restricted = run_restricted_geometry(analysis_hs, neuron_sets, analysis_layer=analysis_layer)
    p1_results["restricted"] = restricted

    # --- Supplementary analyses ---
    if args.supplementary:
        from analysis.phase1_geometry import (
            compute_centroid_differences, evaluate_brain_predictions,
            compute_lda_concept_vectors,
            permutation_test_brain_predictions,
        )

        print("\n--- [SUPPLEMENTARY] Centroid Difference ---")
        cd = compute_centroid_differences(analysis_hs, layer=analysis_layer)
        for pair, val in cd.items():
            print(f"  {pair[0]} vs {pair[1]}: cos = {val:.4f}")
        cd_eval = evaluate_brain_predictions(cd, method_name="centroid_diff")
        cd_matches = sum(1 for v in cd_eval.values() if v.get("match"))
        print(f"  -> {cd_matches}/{len(cd_eval)} matched")
        p1_results["supplementary_centroid_diff"] = {str(k): v for k, v in cd.items()}
        p1_results["supplementary_brain_predictions_centroid"] = cd_eval

        print("\n--- [SUPPLEMENTARY] LDA One-vs-All ---")
        _, lda_cos = compute_lda_concept_vectors(analysis_hs, layer=analysis_layer)
        for pair, val in lda_cos.items():
            print(f"  {pair[0]} vs {pair[1]}: cos = {val:.4f}")
        lda_eval = evaluate_brain_predictions(lda_cos, method_name="lda")
        lda_matches = sum(1 for v in lda_eval.values() if v.get("match"))
        print(f"  -> {lda_matches}/{len(lda_eval)} matched")
        p1_results["supplementary_lda_cosines"] = {str(k): v for k, v in lda_cos.items()}
        p1_results["supplementary_brain_predictions_lda"] = lda_eval

        print("\n--- [SUPPLEMENTARY] LDA Permutation Test ---")
        n_perm = 50 if args.debug else 200
        lda_perm = permutation_test_brain_predictions(analysis_hs, layer=analysis_layer, n_permutations=n_perm)
        print(f"  Observed: {lda_perm['observed_matches']}/6, Null: {lda_perm['null_mean']:.2f} ± {lda_perm['null_std']:.2f}, p = {lda_perm['p_value']:.4f}")
        p1_results["supplementary_lda_permutation"] = lda_perm

    all_results["phase1"] = p1_results
    save_results(p1_results, os.path.join(results_dir, "phase1_geometry.json"))

    # Plots
    try:
        from utils.visualization import (
            plot_compactness, plot_pairwise_similarity_matrix,
            plot_layer_evolution, plot_tsne,
        )
        cats = list(analysis_hs.keys())

        plot_compactness(p1_results["compactness"], save_path=os.path.join(figures_dir, "compactness.png"))
        plot_pairwise_similarity_matrix(
            cka, cats, title="Pairwise CKA",
            save_path=os.path.join(figures_dir, "pairwise_cka.png"),
        )
        cka_evo_np = {k: np.array(v) for k, v in p1_results["layer_evolution_cka"].items()}
        plot_layer_evolution(
            cka_evo_np, title="CKA Layer Evolution", ylabel="CKA",
            save_path=os.path.join(figures_dir, "cka_layer_evolution.png"),
        )
        if "tsne" in p1_results:
            coords = np.array(p1_results["tsne"]["coords"])
            labels = np.array(p1_results["tsne"]["labels"])
            plot_tsne(coords, labels, cats, save_path=os.path.join(figures_dir, "tsne.png"))
        print(f"\nPhase 1 figures saved to {figures_dir}")
    except ImportError as e:
        print(f"\n[WARNING] Could not generate plots: {e}")

    # ===============================================================
    # PHASE 3: Functional Connectivity
    # ===============================================================
    from analysis.phase3_connectivity import run_phase3

    p3_results = run_phase3(
        analysis_hs, neuron_sets=neuron_sets,
        analysis_layer=analysis_layer,
        normalize=config["phase3"]["normalize"],
    )

    W = p3_results.pop("connectivity_matrix")
    np.save(os.path.join(results_dir, "connectivity_matrix.npy"), W)
    all_results["phase3"] = p3_results
    save_results(p3_results, os.path.join(results_dir, "phase3_connectivity.json"))

    try:
        from utils.visualization import plot_connectivity_matrix
        plot_connectivity_matrix(W, p3_results["neuron_labels"], save_path=os.path.join(figures_dir, "connectivity.png"))
    except ImportError:
        pass

    # ===============================================================
    # PHASE 4: Network Topology
    # ===============================================================
    from analysis.phase4_topology import run_phase4

    p4_results = run_phase4(
        W, [tuple(x) if isinstance(x, list) else x for x in p3_results["neuron_labels"]],
        brain_prediction_result=brain_cka,
        threshold_percentile=config["phase4"]["threshold_percentile"],
        n_random_graphs=10 if args.debug else config["phase4"]["n_random_graphs"],
    )
    all_results["phase4"] = p4_results
    save_results(p4_results, os.path.join(results_dir, "phase4_topology.json"))

    try:
        from utils.visualization import plot_brain_likeness_summary
        plot_brain_likeness_summary(p4_results["brain_likeness"], save_path=os.path.join(figures_dir, "brain_likeness.png"))
    except ImportError:
        pass

    # ===============================================================
    # SUMMARY
    # ===============================================================
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)

    print("\n--- Scale 1: Dimension-Level Selectivity ---")
    for cat in categories:
        n = p2_results.get(f"{cat}_n_selected", "?")
        t = p2_results.get(f"{cat}_mean_t", "?")
        if isinstance(t, float):
            print(f"  {cat}: {n} dims, mean t = {t:.3f}")
    iou = p2_results.get("pairwise_overlap_iou", {})
    if iou:
        print(f"  Max IoU: {max(iou.values()):.4f}")
    pl = p2_results.get("per_layer", {})
    if pl:
        print("  Per-layer peaks:")
        for cat in categories:
            if cat in pl:
                print(f"    {cat}: layer {pl[cat]['peak_layer']} (mean t = {pl[cat]['peak_mean_t']:.3f})")

    print("\n--- Scale 2: Representation Geometry ---")
    print(f"  CKA brain predictions: {cka_matches}/{len(brain_cka)}")
    r_cka = restricted.get("brain_predictions_cka_restricted", {})
    r_cka_m = sum(1 for v in r_cka.values() if v.get("match"))
    print(f"  CKA restricted ({restricted.get('n_dims_used', '?')} dims): {r_cka_m}/{len(r_cka)}")
    cc_eval = p1_results.get("brain_predictions_contrast_centroid", {})
    cc_m = sum(1 for v in cc_eval.values() if v.get("match"))
    if cc_eval:
        print(f"  Contrast centroid cosines: {cc_m}/{len(cc_eval)}")

    print("\n--- Scale 3: Network Topology ---")
    ratio = p3_results.get("within_between_ratio")
    if ratio is not None:
        print(f"  Within/between ratio: {ratio:.2f}")
    bl = p4_results.get("brain_likeness", {})
    for k in ["specialization", "small_world"]:
        if k in bl:
            print(f"  {k}: {bl[k]:.4f}")
    print(f"  Brain-likeness composite: {bl.get('composite_score', 'N/A')}")

    print(f"\nResults: {results_dir}")
    print(f"Figures: {figures_dir}")


if __name__ == "__main__":
    main()