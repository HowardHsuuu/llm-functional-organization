#!/usr/bin/env python3
"""
Experiments 2, 3, 4, 5 — Analysis from existing data

Exp 2: Cross-domain ablation control (normalize by layers disrupted)
Exp 3: ToM impairment sanity check (answer concentration analysis)
Exp 4: Selectivity distribution (t-value distributions across heads)
Exp 5: Per-layer CKA profile (from cached hidden states)

Usage:
    python scripts/exp2345_analysis.py \
        --results-dir outputs/results/Llama-3.1-8B_n500 \
        --hs-dir outputs/hidden_states/Llama-3.1-8B_n500
"""

import os, json, argparse
import numpy as np
from collections import Counter

DOMAINS = ["language", "reasoning", "emotion", "tom"]


# =====================================================================
# Experiment 2: Cross-domain ablation control
# =====================================================================

def exp2_cross_domain_control(results_dir):
    """
    From v4 ablation results, build cross-domain damage table
    normalized by number of layers disrupted.
    """
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: Cross-Domain Ablation Control")
    print("=" * 60)

    sweep_path = os.path.join(results_dir, "causal_v4", "ablation_sweep.json")
    with open(sweep_path) as f:
        sweep = json.load(f)

    baseline = sweep["baseline"]
    loc_path = os.path.join(results_dir, "causal_v4", "localization.json")
    with open(loc_path) as f:
        loc_data = json.load(f)

    k_percent = 5.0
    k_key = f"k_{k_percent}"

    print(f"\n  Attn head ablation at k={k_percent}%")
    print(f"\n  Raw damage (Δ accuracy) when ablating domain X's heads:")
    print(f"  {'ablate↓':>12s} | {'n_heads':>7s} {'n_layers':>7s} |" +
          "".join(f" {d[:8]:>8s}" for d in DOMAINS))
    print(f"  {'-'*12}-+-{'-'*16}-+-{'-'*36}")

    damage_table = {}
    for ablate_domain in DOMAINS:
        if "attn_head" not in sweep:
            continue
        attn_data = sweep.get("attn_head", {})
        if ablate_domain not in attn_data:
            continue
        result = attn_data[ablate_domain].get(k_key, {})
        if not result:
            continue

        specific = result.get("specific", {})
        n_units = result.get("n_units", 0)
        n_layers = result.get("n_layers", 0)

        # Get actual layer count from localization
        abl_maps = loc_data[ablate_domain]["attn_head"]["ablation_maps"]
        k_str = str(k_percent)
        if k_str in abl_maps:
            n_layers = len(abl_maps[k_str])
            n_units = sum(len(v) for v in abl_maps[k_str].values())

        row = f"  {ablate_domain:>12s} | {n_units:>7d} {n_layers:>7d} |"
        damages = {}
        for ed in DOMAINS:
            drop = specific.get(ed, baseline[ed]) - baseline[ed]
            damages[ed] = drop
            row += f" {drop:+8.4f}"
        print(row)
        damage_table[ablate_domain] = {
            "damages": damages,
            "n_units": n_units,
            "n_layers": n_layers,
        }

    # Normalized by layers
    print(f"\n  Damage normalized by number of layers disrupted:")
    print(f"  {'ablate↓':>12s} |" +
          "".join(f" {d[:8]:>8s}" for d in DOMAINS))
    print(f"  {'-'*12}-+-{'-'*36}")

    for ablate_domain in DOMAINS:
        if ablate_domain not in damage_table:
            continue
        info = damage_table[ablate_domain]
        n_layers = max(info["n_layers"], 1)
        row = f"  {ablate_domain:>12s} |"
        for ed in DOMAINS:
            norm_drop = info["damages"][ed] / n_layers
            row += f" {norm_drop:+8.5f}"
        print(row)

    # Key question: is reasoning's damage on reasoning greater than
    # other domains' damage on reasoning?
    print(f"\n  Key question: Which domain's heads hurt REASONING most?")
    reas_damages = []
    for ad in DOMAINS:
        if ad in damage_table:
            d = damage_table[ad]["damages"].get("reasoning", 0)
            nl = damage_table[ad]["n_layers"]
            reas_damages.append((ad, d, d/max(nl,1)))
            print(f"    Ablate {ad:>10s} heads → reasoning Δ = {d:+.4f} "
                  f"(per-layer: {d/max(nl,1):+.5f})")

    print(f"\n  Key question: Which domain's heads hurt TOM most?")
    for ad in DOMAINS:
        if ad in damage_table:
            d = damage_table[ad]["damages"].get("tom", 0)
            nl = damage_table[ad]["n_layers"]
            print(f"    Ablate {ad:>10s} heads → ToM Δ = {d:+.4f} "
                  f"(per-layer: {d/max(nl,1):+.5f})")

    return damage_table


# =====================================================================
# Experiment 3: ToM impairment direction check
# =====================================================================

def exp3_tom_impairment_check(results_dir):
    """
    Check if ToM impairment (drop from 0.24 to 0.04) under ToM-head
    ablation is also an artifact of answer distribution.

    For impairment: if ablation makes model STOP outputting the concentrated
    tokens (yes/does/knows), accuracy would drop. But this would be
    distribution shift, not genuine impairment.
    """
    print("\n" + "=" * 60)
    print("EXPERIMENT 3: ToM Impairment Artifact Check")
    print("=" * 60)

    # Check if sanity check results exist
    sc_path = os.path.join(results_dir, "sanity_check_reasoning_tom.json")
    if os.path.exists(sc_path):
        with open(sc_path) as f:
            sc = json.load(f)
        print(f"\n  From sanity check (reasoning MLP ablation):")
        print(f"    Baseline accuracy: {sc['baseline_accuracy']:.3f}")
        print(f"    Ablated accuracy:  {sc['ablated_accuracy']:.3f}")
        print(f"    Wrong→Right: {sc['n_wrong_to_right']}")
        print(f"    Right→Wrong: {sc['n_right_to_wrong']}")

    # Analyze the vulnerability of ToM metric
    print(f"\n  ToM eval metric vulnerability analysis:")
    print(f"    Metric: correct first token in top-5 predictions")
    print(f"    Answer distribution: 50% in 3 tokens (yes/does/knows)")
    print(f"    ")
    print(f"    For IMPAIRMENT (0.24 → 0.04):")
    print(f"    If ablation shifts output distribution AWAY from")
    print(f"    yes/does/knows, accuracy drops. This could be:")
    print(f"      (a) Genuine: model can no longer reason about beliefs")
    print(f"      (b) Artifact: model's output distribution shifts")
    print(f"    ")
    print(f"    Key test: does the same ablation hurt REASONING (ARC)?")
    print(f"    ARC uses 4-choice ABCD with uniform distribution.")
    print(f"    If reasoning drops too, the heads are generally important.")
    print(f"    If reasoning is preserved but ToM drops, it's more selective.")

    # Check from v4 results
    sweep_path = os.path.join(results_dir, "causal_v4", "ablation_sweep.json")
    if os.path.exists(sweep_path):
        with open(sweep_path) as f:
            sweep = json.load(f)
        baseline = sweep["baseline"]

        print(f"\n  From v4 results (tom/attn_head k=5.0%):")
        tom_attn = sweep.get("attn_head", {}).get("tom", {}).get("k_5.0", {})
        if tom_attn:
            spec = tom_attn.get("specific", {})
            rand = tom_attn.get("random_mean", {})
            for ed in DOMAINS:
                sp = spec.get(ed, baseline[ed]) - baseline[ed]
                rn = rand.get(ed, baseline[ed]) - baseline[ed]
                marker = " <--" if ed == "tom" else ""
                print(f"    {ed:>12s}: Δspec={sp:+.4f}  Δrand={rn:+.4f}{marker}")

            # ToM drops but what about reasoning?
            tom_spec = spec.get("tom", baseline["tom"]) - baseline["tom"]
            reas_spec = spec.get("reasoning", baseline["reasoning"]) - baseline["reasoning"]
            lang_spec = spec.get("language", baseline["language"]) - baseline["language"]

            print(f"\n  Interpretation:")
            if abs(reas_spec) > 0.1:
                print(f"    Reasoning also drops {reas_spec:+.4f} → heads are")
                print(f"    generally important, not ToM-selective")
            elif abs(lang_spec) < 0.02 and abs(tom_spec) > 0.1:
                print(f"    Language preserved ({lang_spec:+.4f}), ToM drops "
                      f"({tom_spec:+.4f})")
                print(f"    → ToM impairment may be genuine selective effect")
                print(f"    BUT: answer concentration means magnitude may be inflated")
            else:
                print(f"    Mixed pattern — hard to interpret cleanly")


# =====================================================================
# Experiment 4: Selectivity distribution
# =====================================================================

def exp4_selectivity_distribution(results_dir):
    """
    Plot t-value distributions for all heads across domains.
    Shows whether some domains have heavy-tailed selectivity
    (few very selective heads) vs flat (no standout heads).
    """
    print("\n" + "=" * 60)
    print("EXPERIMENT 4: Selectivity Distribution Analysis")
    print("=" * 60)

    loc_path = os.path.join(results_dir, "causal_v4", "localization.json")
    with open(loc_path) as f:
        loc_data = json.load(f)

    for domain in DOMAINS:
        if domain not in loc_data or "attn_head" not in loc_data[domain]:
            continue

        ranking = loc_data[domain]["attn_head"]["global_ranking"]
        t_values = [t for _, _, t in ranking]

        print(f"\n  {domain.upper()} attention head selectivity:")
        print(f"    Total heads ranked: {len(t_values)}")
        print(f"    Max t-value:  {t_values[0]:.2f}")
        print(f"    Top 10 mean:  {np.mean(t_values[:10]):.2f}")
        print(f"    Top 51 mean:  {np.mean(t_values[:51]):.2f}")
        print(f"    Top 102 mean: {np.mean(t_values[:102]):.2f}")
        print(f"    Median:       {np.median(t_values):.2f}")
        print(f"    Min:          {t_values[-1]:.2f}")

        # Concentration ratio: what fraction of total selectivity
        # is in top 5%?
        total_t = sum(t_values)
        top5pct_t = sum(t_values[:51])
        concentration = top5pct_t / total_t if total_t > 0 else 0
        print(f"    Concentration (top 5% / total): {concentration:.3f}")

        # Percentile of min_t at k=5%
        min_t_5pct = t_values[50] if len(t_values) > 50 else 0
        print(f"    Min t-value at k=5%: {min_t_5pct:.2f}")

        # Distribution shape
        q25 = np.percentile(t_values, 25)
        q75 = np.percentile(t_values, 75)
        print(f"    IQR: [{q25:.2f}, {q75:.2f}]")
        print(f"    Skewness: {float(np.mean(((np.array(t_values) - np.mean(t_values)) / np.std(t_values))**3)):.2f}")

    # Compare across domains
    print(f"\n  Cross-domain comparison:")
    print(f"  {'domain':>12s} | {'max_t':>7s} {'top51':>7s} {'median':>7s} "
          f"{'conc':>7s} {'skew':>7s}")
    print(f"  {'-'*12}-+-{'-'*40}")

    for domain in DOMAINS:
        if domain not in loc_data or "attn_head" not in loc_data[domain]:
            continue
        ranking = loc_data[domain]["attn_head"]["global_ranking"]
        t_values = [t for _, _, t in ranking]
        tv = np.array(t_values)
        total = sum(t_values)
        top51 = sum(t_values[:51])
        conc = top51 / total if total > 0 else 0
        skew = float(np.mean(((tv - tv.mean()) / tv.std())**3))
        print(f"  {domain:>12s} | {t_values[0]:7.1f} {np.mean(t_values[:51]):7.1f} "
              f"{np.median(t_values):7.1f} {conc:7.3f} {skew:7.2f}")


# =====================================================================
# Experiment 5: Per-layer CKA profile
# =====================================================================

def exp5_per_layer_cka(hs_dir):
    """
    Compute pairwise CKA between domains at each layer separately.
    Shows where dissociation emerges in the network depth.
    """
    print("\n" + "=" * 60)
    print("EXPERIMENT 5: Per-Layer CKA Profile")
    print("=" * 60)

    # Load hidden states
    hs_data = {}
    for domain in DOMAINS:
        t_path = os.path.join(hs_dir, f"{domain}_target_hidden_states.npy")
        if os.path.exists(t_path):
            hs_data[domain] = np.load(t_path)  # (N, n_layers, D)
            print(f"  Loaded {domain}: {hs_data[domain].shape}")

    if len(hs_data) < 2:
        print("  Not enough domains loaded. Skipping.")
        return

    n_layers = list(hs_data.values())[0].shape[1]

    def linear_cka(X, Y):
        """Compute linear CKA between two matrices."""
        X = X - X.mean(axis=0)
        Y = Y - Y.mean(axis=0)
        XtX = X.T @ X
        YtY = Y.T @ Y
        XtY = X.T @ Y
        num = np.linalg.norm(XtY, 'fro') ** 2
        denom = np.linalg.norm(XtX, 'fro') * np.linalg.norm(YtY, 'fro')
        return num / denom if denom > 0 else 0

    # Compute per-layer CKA for all pairs
    from itertools import combinations
    pairs = list(combinations(sorted(hs_data.keys()), 2))

    layer_cka = {pair: [] for pair in pairs}

    for layer in range(n_layers):
        for d1, d2 in pairs:
            # Use min samples
            n1 = hs_data[d1].shape[0]
            n2 = hs_data[d2].shape[0]
            n_min = min(n1, n2)

            X = hs_data[d1][:n_min, layer, :]  # (N, D)
            Y = hs_data[d2][:n_min, layer, :]

            cka = linear_cka(X, Y)
            layer_cka[(d1, d2)].append(cka)

    # Print results
    print(f"\n  Per-layer CKA (selected layers):")
    header = f"  {'layer':>6s} |" + "".join(f" {d1[:4]}-{d2[:4]:>4s}" for d1, d2 in pairs)
    print(header)
    print(f"  {'-'*6}-+-{'-'*11*len(pairs)}")

    for layer in range(n_layers):
        if layer % 4 == 0 or layer == n_layers - 1:
            row = f"  {layer:>6d} |"
            for pair in pairs:
                row += f" {layer_cka[pair][layer]:>10.4f}"
            print(row)

    # Summary: early vs mid vs late
    early = list(range(0, n_layers // 3))
    mid = list(range(n_layers // 3, 2 * n_layers // 3))
    late = list(range(2 * n_layers // 3, n_layers))

    print(f"\n  Mean CKA by layer group:")
    print(f"  {'pair':>12s} | {'early':>8s} {'mid':>8s} {'late':>8s} | {'trend':>12s}")
    print(f"  {'-'*12}-+-{'-'*28}-+-{'-'*12}")

    for pair in pairs:
        e_mean = np.mean([layer_cka[pair][l] for l in early])
        m_mean = np.mean([layer_cka[pair][l] for l in mid])
        l_mean = np.mean([layer_cka[pair][l] for l in late])

        if e_mean > m_mean > l_mean:
            trend = "↓ decreasing"
        elif e_mean < m_mean < l_mean:
            trend = "↑ increasing"
        elif m_mean > e_mean and m_mean > l_mean:
            trend = "∧ peak mid"
        elif m_mean < e_mean and m_mean < l_mean:
            trend = "∨ dip mid"
        else:
            trend = "— flat"

        d1, d2 = pair
        label = f"{d1[:4]}-{d2[:4]}"
        print(f"  {label:>12s} | {e_mean:8.4f} {m_mean:8.4f} {l_mean:8.4f} | {trend}")

    return layer_cka


# =====================================================================
# Main
# =====================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, required=True)
    parser.add_argument("--hs-dir", type=str, default=None)
    parser.add_argument("--skip-exp5", action="store_true",
                       help="Skip per-layer CKA (needs hidden states)")
    args = parser.parse_args()

    print("=" * 60)
    print("EXPERIMENTS 2-5: Analysis from Existing Data")
    print("=" * 60)

    # Exp 2
    exp2_cross_domain_control(args.results_dir)

    # Exp 3
    exp3_tom_impairment_check(args.results_dir)

    # Exp 4
    exp4_selectivity_distribution(args.results_dir)

    # Exp 5
    if not args.skip_exp5 and args.hs_dir:
        exp5_per_layer_cka(args.hs_dir)
    else:
        print("\n  [SKIP] Experiment 5: provide --hs-dir to run")

    print("\n" + "=" * 60)
    print("ALL ANALYSES COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()