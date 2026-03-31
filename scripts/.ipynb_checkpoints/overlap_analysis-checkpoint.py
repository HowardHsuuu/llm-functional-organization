#!/usr/bin/env python3
"""
Overlap Analysis: Do domain-selective attention heads overlap across domains?

Reads localization.json from causal_v4 and computes:
1. Pairwise IoU between domain-selective head sets (at each k%)
2. Exact overlap counts and which heads are shared
3. Cross-domain ablation control: compare how much each domain's heads
   hurt each task vs random

Usage:
    python scripts/overlap_analysis.py \
        --results-dir outputs/results/Llama-3.1-8B_n500
"""

import os, json, argparse
import numpy as np
from itertools import combinations

DOMAINS = ["language", "reasoning", "emotion", "tom"]


def load_head_sets(loc_data, k_percent):
    """Extract sets of (layer, head_idx) for each domain at given k%."""
    k_key = str(k_percent)
    head_sets = {}

    for domain in DOMAINS:
        if domain not in loc_data:
            continue
        if "attn_head" not in loc_data[domain]:
            continue

        abl_maps = loc_data[domain]["attn_head"]["ablation_maps"]

        if k_key in abl_maps:
            abl_map = abl_maps[k_key]
        elif float(k_key) in abl_maps:
            abl_map = abl_maps[float(k_key)]
        else:
            print(f"  [WARN] {domain} has no k={k_percent}% ablation map")
            continue

        heads = set()
        for layer, head_list in abl_map.items():
            for h in head_list:
                heads.add((int(layer), int(h)))
        head_sets[domain] = heads

    return head_sets


def compute_pairwise_overlap(head_sets):
    """Compute IoU and overlap for all domain pairs."""
    domains = sorted(head_sets.keys())
    results = {}

    for d1, d2 in combinations(domains, 2):
        s1 = head_sets[d1]
        s2 = head_sets[d2]
        intersection = s1 & s2
        union = s1 | s2
        iou = len(intersection) / len(union) if union else 0
        overlap_in_d1 = len(intersection) / len(s1) if s1 else 0
        overlap_in_d2 = len(intersection) / len(s2) if s2 else 0

        results[(d1, d2)] = {
            "intersection": len(intersection),
            "union": len(union),
            "iou": iou,
            "size_d1": len(s1),
            "size_d2": len(s2),
            "overlap_pct_d1": overlap_in_d1,
            "overlap_pct_d2": overlap_in_d2,
            "shared_heads": sorted(intersection),
        }

    return results


def print_overlap_matrix(head_sets, overlap_results, k_percent):
    """Print overlap matrix."""
    domains = sorted(head_sets.keys())

    print(f"\n  === k={k_percent}% Attention Head Overlap ===")
    print(f"\n  Set sizes: " +
          ", ".join(f"{d}={len(head_sets[d])}" for d in domains))

    # IoU matrix
    print(f"\n  Pairwise IoU:")
    header = f"  {'':>12s} |" + "".join(f" {d[:8]:>8s}" for d in domains)
    print(header)
    print(f"  {'-'*12}-+-{'-'*8*len(domains)}")

    for d1 in domains:
        row = f"  {d1:>12s} |"
        for d2 in domains:
            if d1 == d2:
                row += f" {'1.000':>8s}"
            else:
                key = (min(d1, d2), max(d1, d2))
                iou = overlap_results[key]["iou"]
                row += f" {iou:8.3f}"
        print(row)

    # Intersection counts
    print(f"\n  Pairwise intersection counts:")
    header = f"  {'':>12s} |" + "".join(f" {d[:8]:>8s}" for d in domains)
    print(header)
    print(f"  {'-'*12}-+-{'-'*8*len(domains)}")

    for d1 in domains:
        row = f"  {d1:>12s} |"
        for d2 in domains:
            if d1 == d2:
                row += f" {len(head_sets[d1]):>8d}"
            else:
                key = (min(d1, d2), max(d1, d2))
                row += f" {overlap_results[key]['intersection']:>8d}"
        print(row)

    # Detail for each pair
    print(f"\n  Pairwise details:")
    for (d1, d2), info in sorted(overlap_results.items()):
        print(f"    {d1}-{d2}: {info['intersection']}/{info['union']} "
              f"(IoU={info['iou']:.3f}), "
              f"{info['overlap_pct_d1']*100:.1f}% of {d1}, "
              f"{info['overlap_pct_d2']*100:.1f}% of {d2}")
        if info['shared_heads']:
            heads_str = ", ".join(f"L{l}H{h}" for l, h in info['shared_heads'][:20])
            if len(info['shared_heads']) > 20:
                heads_str += f" ... (+{len(info['shared_heads'])-20} more)"
            print(f"      Shared: {heads_str}")


def analyze_head_layer_distribution(head_sets):
    """Show which layers the selective heads come from."""
    print(f"\n  Per-layer head distribution:")

    domains = sorted(head_sets.keys())
    all_layers = set()
    for heads in head_sets.values():
        for l, h in heads:
            all_layers.add(l)

    # Print compact table
    layers = sorted(all_layers)
    header = f"  {'layer':>6s} |" + "".join(f" {d[:4]:>4s}" for d in domains)
    print(header)
    print(f"  {'-'*6}-+-{'-'*5*len(domains)}")

    for layer in layers:
        row = f"  {layer:>6d} |"
        has_any = False
        for d in domains:
            count = sum(1 for l, h in head_sets[d] if l == layer)
            if count > 0:
                has_any = True
            row += f" {count:>4d}"
        if has_any:
            print(row)


def cross_domain_control_analysis(loc_data, k_percent):
    """
    For each domain pair, check if domain A's selective heads
    are more important for task A than domain B's selective heads.
    Uses the global ranking t-values as proxy for importance.
    """
    print(f"\n  === Cross-Domain Importance Analysis (k={k_percent}%) ===")
    print(f"  For each cell: mean t-value of row-domain's heads")
    print(f"  evaluated on column-domain's ranking")

    k_key = str(k_percent)
    domains = sorted(d for d in DOMAINS if d in loc_data
                    and "attn_head" in loc_data[d])

    # Build t-value lookup for each domain
    t_lookups = {}
    for domain in domains:
        ranking = loc_data[domain]["attn_head"]["global_ranking"]
        lookup = {}
        for layer, head, t_val in ranking:
            lookup[(int(layer), int(head))] = float(t_val)
        t_lookups[domain] = lookup

    # Build head sets
    head_sets = load_head_sets(loc_data, k_percent)

    # For each domain's selective heads, compute their mean t-value
    # in every other domain's ranking
    print(f"\n  {'heads_from↓':>12s} |" +
          "".join(f" {d[:8]:>8s}" for d in domains) +
          " | interpretation")
    print(f"  {'-'*12}-+-{'-'*8*len(domains)}-+-{'-'*30}")

    for source_domain in domains:
        source_heads = head_sets[source_domain]
        row = f"  {source_domain:>12s} |"

        t_values = {}
        for target_domain in domains:
            target_lookup = t_lookups[target_domain]
            vals = [target_lookup.get(h, 0.0) for h in source_heads]
            mean_t = np.mean(vals) if vals else 0
            t_values[target_domain] = mean_t
            row += f" {mean_t:8.1f}"

        # Interpretation: is source domain's heads most selective for source?
        own_t = t_values[source_domain]
        max_other = max(v for d, v in t_values.items() if d != source_domain)
        if own_t > max_other:
            interp = "✓ most selective for own"
        else:
            best = max(t_values, key=t_values.get)
            interp = f"✗ most selective for {best}"
        row += f" | {interp}"
        print(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, required=True)
    parser.add_argument("--k-percents", type=str, default="1.0,5.0,10.0")
    args = parser.parse_args()

    k_percents = [float(x) for x in args.k_percents.split(",")]

    causal_dir = os.path.join(args.results_dir, "causal_v4")
    loc_path = os.path.join(causal_dir, "localization.json")

    print("=" * 60)
    print("ATTENTION HEAD OVERLAP ANALYSIS")
    print("=" * 60)

    with open(loc_path) as f:
        loc_data = json.load(f)

    for kp in k_percents:
        print(f"\n{'='*60}")
        head_sets = load_head_sets(loc_data, kp)

        if len(head_sets) < 2:
            print(f"  Not enough domains with heads at k={kp}%")
            continue

        overlap_results = compute_pairwise_overlap(head_sets)
        print_overlap_matrix(head_sets, overlap_results, kp)
        analyze_head_layer_distribution(head_sets)

    # Cross-domain importance
    print(f"\n{'='*60}")
    cross_domain_control_analysis(loc_data, k_percents[1])  # use k=5%

    # Save
    save_path = os.path.join(causal_dir, "head_overlap_analysis.json")
    save_data = {}
    for kp in k_percents:
        head_sets = load_head_sets(loc_data, kp)
        overlap = compute_pairwise_overlap(head_sets)
        save_data[str(kp)] = {
            f"{d1}-{d2}": {k: v for k, v in info.items()
                          if k != "shared_heads"}
            for (d1, d2), info in overlap.items()
        }
        save_data[str(kp)]["head_sets"] = {
            d: [list(h) for h in sorted(heads)]
            for d, heads in head_sets.items()
        }
    with open(save_path, "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"\n  Saved: {save_path}")


if __name__ == "__main__":
    main()