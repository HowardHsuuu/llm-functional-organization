#!/usr/bin/env python3
"""
Cross-task specificity analysis + Jamaa-style bottom-1% control.

TWO FUNCTIONS:
  1. analyze_cross_task_matrix: extract the 4x4 specificity matrix from existing
     exp1_sweep.json files (no re-running needed — Exp 1 already measures
     all dm in DOMAINS under each ablate in DOMAINS).
  2. run_bottom_k_control: add Jamaa's bottom-1% ablation as an additional
     control. This requires an actual new run because exp1 uses anti_selective
     (|t|-bottom) not magnitude-bottom. These are different things:
       - anti_selective: least-selective by |t|-statistic (could be high-activity
         but undifferentiated units)
       - bottom-k by magnitude: low-activity units
     Jamaa 2025 specifically reports magnitude-bottom.

Usage:
  # Just analyze existing exp1 output
  python cross_task_analysis.py analyze \\
      --results-dir outputs/results_absfix/Llama-3.1-8B_n500

  # Run magnitude-bottom-k control (needs model + HS loaded)
  # This is invoked from run_everything.py, not standalone — see patch.
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


DOMAINS = ["language", "reasoning", "emotion", "tom"]


# ============================================================
# PART 1: Extract cross-task specificity matrix from existing Exp 1 data
# ============================================================

def extract_cross_task_matrix(exp1_json: Dict, k: int) -> Dict:
    """
    From exp1_sweep.json, extract:
      matrix[ablate_domain][test_domain] = specific_loss - baseline_loss

    This is already measured — Exp 1 loops over DOMAINS twice (ablate × test).

    Returns:
      {
        "k": k,
        "baseline": {dm: loss for dm in DOMAINS},
        "specific_matrix":    {ablate: {test: loss}},       # ablate-top-k dims, test domain
        "random_matrix":      {ablate: {test: mean_loss}},  # mean over random_runs
        "random_std_matrix":  {ablate: {test: std_loss}},
        "anti_matrix":        {ablate: {test: loss}},       # anti-selective dims
        "delta_specific":     {ablate: {test: loss_increase}},
        "delta_random":       {ablate: {test: mean_loss_increase}},
        "delta_anti":         {ablate: {test: loss_increase}},
        "specificity_score":  {ablate: self_delta - mean_off_diag_delta},
      }
    """
    result = {"k": k, "baseline": {}, "specific_matrix": {}, "random_matrix": {},
              "random_std_matrix": {}, "anti_matrix": {},
              "delta_specific": {}, "delta_random": {}, "delta_anti": {},
              "specificity_score": {}}

    # grab baseline from first domain with data
    for dm in DOMAINS:
        if dm in exp1_json:
            result["baseline"] = {d: v["loss"] for d, v in exp1_json[dm].get("baseline", {}).items()}
            break

    for ablate in DOMAINS:
        if ablate not in exp1_json:
            continue
        sweep = exp1_json[ablate].get("sweep", {})
        if str(k) not in sweep:
            # try as int, float
            if k in sweep:
                row = sweep[k]
            else:
                continue
        else:
            row = sweep[str(k)]

        # specific
        spec = row.get("domain_specific", {})
        result["specific_matrix"][ablate] = {d: spec.get(d, {}).get("loss") for d in DOMAINS}

        # anti
        anti = row.get("anti_selective", {})
        result["anti_matrix"][ablate] = {d: anti.get(d, {}).get("loss") for d in DOMAINS}

        # random — mean across runs
        rand_runs = row.get("random_runs", [])
        if rand_runs:
            rand_means = {}
            rand_stds = {}
            for d in DOMAINS:
                losses = [r.get(d, {}).get("loss") for r in rand_runs
                          if r.get(d, {}).get("loss") is not None]
                if losses:
                    rand_means[d] = float(np.mean(losses))
                    rand_stds[d] = float(np.std(losses))
                else:
                    rand_means[d] = None
                    rand_stds[d] = None
            result["random_matrix"][ablate] = rand_means
            result["random_std_matrix"][ablate] = rand_stds

        # deltas
        bl = result["baseline"]
        result["delta_specific"][ablate] = {
            d: (result["specific_matrix"][ablate][d] - bl[d])
            if (bl.get(d) is not None and result["specific_matrix"][ablate].get(d) is not None)
            else None
            for d in DOMAINS
        }
        result["delta_anti"][ablate] = {
            d: (result["anti_matrix"][ablate][d] - bl[d])
            if (bl.get(d) is not None and result["anti_matrix"][ablate].get(d) is not None)
            else None
            for d in DOMAINS
        }
        if ablate in result["random_matrix"]:
            result["delta_random"][ablate] = {
                d: (result["random_matrix"][ablate][d] - bl[d])
                if (bl.get(d) is not None and result["random_matrix"][ablate].get(d) is not None)
                else None
                for d in DOMAINS
            }

        # specificity score: self-delta - mean off-diagonal delta
        self_delta = result["delta_specific"][ablate].get(ablate)
        off_diag = [result["delta_specific"][ablate].get(d)
                    for d in DOMAINS if d != ablate]
        off_diag = [v for v in off_diag if v is not None]
        if self_delta is not None and off_diag:
            result["specificity_score"][ablate] = float(self_delta - np.mean(off_diag))

    # ================================================================
    # Fragility-normalized σ matrix + interaction contrast (IC)
    # σ[A→B] = (δ_specific[A][B] - mean_δ_random[B]) / (δ_specific[B][B] - mean_δ_random[B])
    #
    # Task-fragility baseline: per test domain B, average δ_random over all
    # ablate domains' random_runs. This is "expected δ on B when ablating k
    # arbitrary dimensions" — our proxy for how fragile task B is.
    # ================================================================
    # Build two separate structures:
    # 1. fragility[B]: global fragility per test domain (pooled across ablates)
    #    used in the numerator/denominator of sigma and IC
    # 2. random_runs_by_ablate[A]: per-ablate list of run dicts, used for proper
    #    within-ablate permutation test null
    fragility = {}
    fragility_samples = {d: [] for d in DOMAINS}
    random_runs_by_ablate = {}  # ablate -> list of {test_domain: delta}
    for ablate in DOMAINS:
        if ablate not in exp1_json:
            continue
        sweep = exp1_json[ablate].get("sweep", {})
        k_key = str(k) if str(k) in sweep else (k if k in sweep else None)
        if k_key is None:
            continue
        rand_runs = sweep[k_key].get("random_runs", [])
        bl = result["baseline"]
        per_ablate_runs = []
        for run in rand_runs:
            run_deltas = {}
            for d in DOMAINS:
                loss = run.get(d, {}).get("loss")
                if loss is not None and bl.get(d) is not None:
                    run_deltas[d] = loss - bl[d]
                    fragility_samples[d].append(run_deltas[d])
            if len(run_deltas) == len(DOMAINS):
                per_ablate_runs.append(run_deltas)
        if per_ablate_runs:
            random_runs_by_ablate[ablate] = per_ablate_runs
    for d in DOMAINS:
        fragility[d] = float(np.mean(fragility_samples[d])) if fragility_samples[d] else None

    result["fragility"] = fragility
    result["fragility_n_samples"] = {d: len(v) for d, v in fragility_samples.items()}

    # σ matrix
    result["sigma_matrix"] = {}
    for ablate in DOMAINS:
        if ablate not in result["delta_specific"]:
            continue
        row = {}
        for test in DOMAINS:
            d_spec = result["delta_specific"][ablate].get(test)
            d_frag = fragility.get(test)
            d_spec_self = result["delta_specific"].get(test, {}).get(test)
            if (d_spec is None or d_frag is None or d_spec_self is None):
                row[test] = None
                continue
            self_signal = d_spec_self - d_frag
            if abs(self_signal) < 1e-6:
                row[test] = None
                continue
            row[test] = float((d_spec - d_frag) / self_signal)
        result["sigma_matrix"][ablate] = row

    # Interaction contrast: IC[A] = (δ_spec[A,A] - fragility[A]) - mean_{B≠A}(δ_spec[A,B] - fragility[B])
    result["IC"] = {}
    result["IC_pvalue_permutation"] = {}
    result["IC_pvalue_permutation_conservative"] = {}
    result["IC_ci95"] = {}  # bootstrap CI via resampling random_runs
    result["IC_vs_anti"] = {}  # compare: is specific IC > anti-selective IC?
    result["IC_vs_anti_pvalue"] = {}

    # Anti-selective excess (if available): δ_anti[A,B] - fragility[B]
    anti_excess = {}
    if result.get("delta_anti"):
        for ablate in DOMAINS:
            if ablate in result["delta_anti"]:
                row = result["delta_anti"][ablate]
                if all(row.get(d) is not None for d in DOMAINS):
                    anti_excess[ablate] = {d: row[d] - fragility[d] for d in DOMAINS
                                            if fragility.get(d) is not None}

    for ablate in DOMAINS:
        if ablate not in result["delta_specific"]:
            continue
        d_spec = result["delta_specific"][ablate]
        if any(d_spec.get(d) is None for d in DOMAINS):
            continue
        if any(fragility.get(d) is None for d in DOMAINS):
            continue
        excess = {d: d_spec[d] - fragility[d] for d in DOMAINS}
        self_ex = excess[ablate]
        off_ex = [excess[d] for d in DOMAINS if d != ablate]
        ic = float(self_ex - np.mean(off_ex))
        result["IC"][ablate] = ic

        # ==== Primary null: draw one full random_run OF THIS ABLATE ====
        ablate_runs = random_runs_by_ablate.get(ablate, [])
        n_perm = 5000
        rng = np.random.RandomState(42)
        if len(ablate_runs) >= 2:
            null_ICs = []
            for _ in range(n_perm):
                run = ablate_runs[rng.randint(len(ablate_runs))]
                null_excess = {d: run[d] - fragility[d] for d in DOMAINS}
                null_ic = null_excess[ablate] - np.mean(
                    [null_excess[d] for d in DOMAINS if d != ablate])
                null_ICs.append(null_ic)
            p = float(np.mean(np.array(null_ICs) >= ic))
            result["IC_pvalue_permutation"][ablate] = p
        else:
            result["IC_pvalue_permutation"][ablate] = None

        # ==== Secondary null (more conservative): pool all 20 fragility samples ====
        null_ICs2 = []
        rng2 = np.random.RandomState(43)
        for _ in range(n_perm):
            resampled = {d: rng2.choice(fragility_samples[d]) if fragility_samples[d]
                         else fragility[d] for d in DOMAINS}
            null_excess = {d: resampled[d] - fragility[d] for d in DOMAINS}
            null_ic = null_excess[ablate] - np.mean(
                [null_excess[d] for d in DOMAINS if d != ablate])
            null_ICs2.append(null_ic)
        p2 = float(np.mean(np.array(null_ICs2) >= ic))
        result["IC_pvalue_permutation_conservative"][ablate] = p2

        # ==== Bootstrap CI on IC ====
        # We only have 1 δ_specific[A,*] observation per k, so we can't bootstrap
        # δ_specific directly. What we CAN bootstrap is the fragility estimate
        # (pull different subsets of random_runs), and see how much IC changes.
        # This gives us an error bar driven by baseline uncertainty.
        boot_ICs = []
        rng3 = np.random.RandomState(44)
        n_boot = 2000
        for _ in range(n_boot):
            # bootstrap fragility: resample from fragility_samples[d]
            boot_frag = {}
            for d in DOMAINS:
                s = fragility_samples[d]
                if s:
                    resampled_s = [rng3.choice(s) for _ in range(len(s))]
                    boot_frag[d] = np.mean(resampled_s)
                else:
                    boot_frag[d] = fragility[d]
            boot_excess = {d: d_spec[d] - boot_frag[d] for d in DOMAINS}
            boot_ic = boot_excess[ablate] - np.mean(
                [boot_excess[d] for d in DOMAINS if d != ablate])
            boot_ICs.append(boot_ic)
        lo = float(np.percentile(boot_ICs, 2.5))
        hi = float(np.percentile(boot_ICs, 97.5))
        result["IC_ci95"][ablate] = [lo, hi]

        # ==== IC vs anti-selective (Jamaa-style comparison) ====
        # Is specific-ablation IC > anti-selective-ablation IC?
        # Anti-selective uses lowest-|t| dims (least selective) as the "null
        # ablation" — if even they produce positive IC, specific-ablation is
        # not distinguishable.
        if ablate in anti_excess and len(anti_excess[ablate]) == len(DOMAINS):
            ae = anti_excess[ablate]
            anti_ic = ae[ablate] - np.mean([ae[d] for d in DOMAINS if d != ablate])
            result["IC_vs_anti"][ablate] = {
                "IC_specific": ic,
                "IC_anti": float(anti_ic),
                "diff": float(ic - anti_ic),
            }

    return result


def analyze(results_dir: Path, output_path: Optional[Path] = None,
            k_values=(1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)):
    """Run extraction for all k values, save to results_dir/cross_task_matrix.json."""
    exp1_path = results_dir / "causal_validation" / "exp1_sweep.json"
    if not exp1_path.exists():
        raise FileNotFoundError(f"Expected {exp1_path}")

    with open(exp1_path) as f:
        exp1 = json.load(f)

    # pick k values that are actually in the data
    available_k = set()
    for dm in DOMAINS:
        if dm in exp1 and "sweep" in exp1[dm]:
            available_k.update(int(k) for k in exp1[dm]["sweep"].keys())

    wanted_k = [k for k in k_values if k in available_k]
    if not wanted_k:
        wanted_k = sorted(available_k)[-3:]  # use last 3 if preferred ones missing

    out = {"available_k": sorted(available_k), "matrices": {}}
    for k in wanted_k:
        out["matrices"][str(k)] = extract_cross_task_matrix(exp1, k)

    if output_path is None:
        output_path = results_dir / "causal_validation" / "cross_task_matrix.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"Cross-task matrix saved to {output_path}")
    print_summary(out)
    return out


def print_summary(out: Dict):
    """Print a readable summary of specificity."""
    for k_str, mat in out["matrices"].items():
        print(f"\n=== k = {k_str} ===")
        print("  Baseline losses:", {d: f"{v:.3f}" if v else "—" for d, v in mat["baseline"].items()})

        # Task fragility per test domain
        if "fragility" in mat:
            print("\n  Task fragility (mean δ_random per test domain, over all ablate×run):")
            for d in DOMAINS:
                frag = mat["fragility"].get(d)
                n = mat.get("fragility_n_samples", {}).get(d, 0)
                if frag is not None:
                    print(f"    {d:>10s}: {frag:+.3f}  (n={n} samples)")

        print("\n  Raw specificity score (self_delta - mean_off_diag_delta):")
        for ablate, score in mat["specificity_score"].items():
            print(f"    {ablate:>10s}: {score:+.3f}")

        print("\n  delta_specific matrix (rows=ablate, cols=test):")
        print(f"    {'':>10s} " + " ".join(f"{d:>10s}" for d in DOMAINS))
        for ablate in DOMAINS:
            if ablate in mat["delta_specific"]:
                row = mat["delta_specific"][ablate]
                vals = " ".join(f"{row.get(d, float('nan')):>+10.3f}" if row.get(d) is not None else f"{'—':>10s}"
                               for d in DOMAINS)
                print(f"    {ablate:>10s} {vals}")

        # sigma matrix
        if "sigma_matrix" in mat and mat["sigma_matrix"]:
            print("\n  σ matrix (fragility-normalized; each row: ablate A on each test B):")
            print(f"    {'':>10s} " + " ".join(f"{d:>10s}" for d in DOMAINS))
            for ablate in DOMAINS:
                if ablate in mat["sigma_matrix"]:
                    row = mat["sigma_matrix"][ablate]
                    vals = " ".join(f"{row.get(d, float('nan')):>+10.3f}" if row.get(d) is not None else f"{'—':>10s}"
                                    for d in DOMAINS)
                    print(f"    {ablate:>10s} {vals}")

        # IC + p + CI + anti-selective comparison
        if "IC" in mat and mat["IC"]:
            print("\n  Interaction contrast  IC[A] = (δ_self − fragility_self) − mean_{B≠A}(δ_off − fragility_off):")
            print(f"    {'domain':>10s}  {'IC':>8s}  {'CI95':>18s}  "
                  f"{'p (perm)':>10s}  {'IC_anti':>8s}  {'verdict':>12s}")
            for ablate in DOMAINS:
                if ablate in mat["IC"]:
                    ic = mat["IC"][ablate]
                    p = mat.get("IC_pvalue_permutation", {}).get(ablate)
                    ci = mat.get("IC_ci95", {}).get(ablate)
                    anti = mat.get("IC_vs_anti", {}).get(ablate, {}).get("IC_anti")
                    if p is None:
                        v = "—"
                    elif p < 0.01:
                        v = "✓✓ p<.01"
                    elif p < 0.05:
                        v = "✓ p<.05"
                    elif p < 0.10:
                        v = "~ p<.10"
                    else:
                        v = "✗ n.s."
                    pstr = f"{p:.4f}" if p is not None else "—"
                    cistr = f"[{ci[0]:+.2f},{ci[1]:+.2f}]" if ci else "—"
                    antistr = f"{anti:+.3f}" if anti is not None else "—"
                    print(f"    {ablate:>10s}  {ic:>+8.3f}  {cistr:>18s}  "
                          f"{pstr:>10s}  {antistr:>8s}  {v:>12s}")


def adaptive_k_crossmodel(json_1b: Path, json_8b: Path, output_path: Optional[Path] = None,
                           D_1b: int = 2048, D_8b: int = 4096):
    """
    Cross-model adaptive k* analysis.

    Two complementary views:
      (A) RATIO-MATCHED: k/D held constant. 1B @ k=50 ≈ 8B @ k=100 ≈ 2.5% of D.
          This is the principled version — k in absolute units is NOT comparable
          across models of different dimensionality.
      (B) IC-MAXIMIZING (per-model k*): each model picks k* that maximizes its
          IC[A]; check whether domain passes at that k on the OTHER model's
          ratio-matched k. Beware: this is post-hoc selection.

    D_1b, D_8b: hidden dimension sizes for ratio normalization.
    """
    with open(json_1b) as f:
        data_1b = json.load(f)
    with open(json_8b) as f:
        data_8b = json.load(f)

    def get_ic(data, domain, k):
        m = data.get("matrices", {}).get(str(k))
        if m is None:
            return None
        return m.get("IC", {}).get(domain)

    def get_p(data, domain, k):
        m = data.get("matrices", {}).get(str(k))
        if m is None:
            return None
        return m.get("IC_pvalue_permutation", {}).get(domain)

    def get_frag(data, d, k):
        m = data.get("matrices", {}).get(str(k))
        if m is None:
            return None
        return m.get("fragility", {}).get(d)

    ks_1b = sorted(int(k) for k in data_1b.get("matrices", {}).keys())
    ks_8b = sorted(int(k) for k in data_8b.get("matrices", {}).keys())

    print(f"\n{'='*78}")
    print(f"  Adaptive-k cross-model analysis")
    print(f"  1B D={D_1b}, 8B D={D_8b}  (ratio k/D matters, not absolute k)")
    print(f"{'='*78}")
    print(f"\n  ks available: 1B={ks_1b}, 8B={ks_8b}")

    # -----------------------------------------------------------------
    # (A) RATIO-MATCHED VIEW
    # -----------------------------------------------------------------
    # For each (1B, 8B) k pair with similar k/D ratio, show IC comparison
    target_ratios = [0.01, 0.025, 0.05, 0.10, 0.25]  # 1%, 2.5%, 5%, 10%, 25%

    def closest_k(ks, target):
        return min(ks, key=lambda k: abs(k - target))

    print(f"\n  --- (A) Ratio-matched comparison ---")
    print(f"  Expected fragility behaviour:")
    print(f"  - At low k/D (<1%): fragility low, IC visible if selectivity real")
    print(f"  - At high k/D (>10%): fragility dominates, IC drowns in noise")
    print(f"\n  {'ratio':>7}  {'1B k':>5}  {'8B k':>5}  "
          f"{'frag_1B':>10}  {'frag_8B':>10}")
    for ratio in target_ratios:
        k1 = closest_k(ks_1b, ratio * D_1b)
        k8 = closest_k(ks_8b, ratio * D_8b)
        # fragility as mean over domains
        f1 = [get_frag(data_1b, d, k1) for d in DOMAINS]
        f8 = [get_frag(data_8b, d, k8) for d in DOMAINS]
        f1 = [x for x in f1 if x is not None]
        f8 = [x for x in f8 if x is not None]
        mf1 = f"{np.mean(f1):+.3f}" if f1 else "—"
        mf8 = f"{np.mean(f8):+.3f}" if f8 else "—"
        print(f"  {ratio*100:>6.1f}%  {k1:>5d}  {k8:>5d}  {mf1:>10s}  {mf8:>10s}")

    print(f"\n  {'ratio':>7}  {'domain':>10}  "
          f"{'IC_1B':>8}  {'p_1B':>8}  "
          f"{'IC_8B':>8}  {'p_8B':>8}  {'verdict':>14}")
    ratio_results = {}
    for ratio in target_ratios:
        k1 = closest_k(ks_1b, ratio * D_1b)
        k8 = closest_k(ks_8b, ratio * D_8b)
        for d in DOMAINS:
            ic1 = get_ic(data_1b, d, k1)
            p1 = get_p(data_1b, d, k1)
            ic8 = get_ic(data_8b, d, k8)
            p8 = get_p(data_8b, d, k8)
            s_ic1 = f"{ic1:+.3f}" if ic1 is not None else "—"
            s_p1 = f"{p1:.3f}" if p1 is not None else "—"
            s_ic8 = f"{ic8:+.3f}" if ic8 is not None else "—"
            s_p8 = f"{p8:.3f}" if p8 is not None else "—"
            # Verdict
            pass_1 = ic1 is not None and p1 is not None and ic1 > 0 and p1 < 0.10
            pass_8 = ic8 is not None and p8 is not None and ic8 > 0 and p8 < 0.10
            dir_ok_1 = ic1 is not None and ic1 > 0
            dir_ok_8 = ic8 is not None and ic8 > 0
            if pass_1 and pass_8:
                v = "✓✓ both sig"
            elif (pass_1 and dir_ok_8) or (pass_8 and dir_ok_1):
                v = "✓ one sig"
            elif dir_ok_1 and dir_ok_8:
                v = "~ both dir+"
            else:
                v = "✗ fail"
            print(f"  {ratio*100:>6.1f}%  {d:>10s}  "
                  f"{s_ic1:>8}  {s_p1:>8}  {s_ic8:>8}  {s_p8:>8}  {v:>14}")
            ratio_results[(ratio, d)] = {
                "k_1B": k1, "k_8B": k8,
                "IC_1B": ic1, "p_1B": p1,
                "IC_8B": ic8, "p_8B": p8,
                "verdict": v,
            }

    # -----------------------------------------------------------------
    # (B) Per-model IC-maximizing k* (post-hoc, reporting for completeness)
    # -----------------------------------------------------------------
    common_ks = sorted(set(ks_1b) & set(ks_8b))
    print(f"\n  --- (B) Per-model IC-maximizing k* (post-hoc, at shared absolute k ---")
    print(f"       WARNING: absolute k is not comparable across models.")
    print(f"       This view is for reference only; view (A) is the principled one.")
    print(f"\n  IC[A] at each common k on both models:")
    print(f"    {'domain':>10s}  " +
          "   ".join(f"{'k='+str(k):>15s}" for k in common_ks))
    print(f"    {'':>10s}  " + "   ".join(f"{'1B     8B':>15s}" for k in common_ks))
    for d in DOMAINS:
        row = f"    {d:>10s}  "
        for k in common_ks:
            ic1 = get_ic(data_1b, d, k)
            ic8 = get_ic(data_8b, d, k)
            s1 = f"{ic1:+.2f}" if ic1 is not None else "—"
            s8 = f"{ic8:+.2f}" if ic8 is not None else "—"
            row += f"   {s1:>6} {s8:>6} "
        print(row)

    # -----------------------------------------------------------------
    # Final summary
    # -----------------------------------------------------------------
    print(f"\n{'='*78}")
    print(f"  FINAL VERDICT per domain (ratio-matched view)")
    print(f"  Robust = passes p<.10 at matched k/D in BOTH models")
    print(f"{'='*78}")
    final = {}
    for d in DOMAINS:
        # count in how many ratios both pass
        double_pass_ratios = []
        single_pass_ratios = []
        directional_ratios = []
        for ratio in target_ratios:
            r = ratio_results[(ratio, d)]
            if "both sig" in r["verdict"]:
                double_pass_ratios.append(ratio)
            elif "one sig" in r["verdict"]:
                single_pass_ratios.append(ratio)
            elif "both dir+" in r["verdict"]:
                directional_ratios.append(ratio)
        if double_pass_ratios:
            v = f"✓✓ robust at k/D={double_pass_ratios}"
        elif single_pass_ratios:
            v = f"✓ partial (sig in one model at k/D={single_pass_ratios})"
        elif directional_ratios:
            v = f"~ directional-only (both positive at k/D={directional_ratios})"
        else:
            v = "✗ no replication"
        final[d] = {"verdict": v,
                    "double_pass": double_pass_ratios,
                    "single_pass": single_pass_ratios,
                    "directional": directional_ratios}
        print(f"    {d:>10s}: {v}")

    out = {
        "ratio_matched_results": {f"{r}_{d}": v for (r, d), v in ratio_results.items()},
        "final_verdict": final,
        "D_1B": D_1b,
        "D_8B": D_8b,
    }
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\n  Saved: {output_path}")
    return out


# ============================================================
# PART 2: Magnitude-bottom-k control (Jamaa baseline)
#
# This runs when invoked from run_everything.py. It requires an active
# model + hidden_states + eval_data. Uses the AblationHook from the
# orchestrator.
# ============================================================

def run_bottom_k_by_magnitude(model, tokenizer, localizer_hs, analysis_hs,
                               eval_data, k_values, AblationHook,
                               compute_loss_fn, eval_texts_fn, max_eval_samples,
                               log_fn=print):
    """
    Jamaa-style bottom-k control: rank dims by MEAN ABSOLUTE ACTIVATION
    (across all localizer target stimuli, last layer), take the bottom-k.

    This is distinct from anti_selective (bottom by |t|) because a unit
    with near-zero mean activity may have very low |t| simply from variance,
    not from functional selectivity.

    Returns:
      {ablate_domain: {k: {test_domain: loss}}}
    """
    D = list(analysis_hs.values())[0].shape[2]

    # magnitude-bottom ranking: use target stimuli (not target - control)
    # rank = mean |activation| across samples at last layer
    bottom_ranks = {}
    for ablate in DOMAINS:
        t_key = f"{ablate}_target"
        if t_key not in localizer_hs:
            continue
        T = localizer_hs[t_key][:, -1, :]  # (n, D)
        mean_abs = np.abs(T).mean(axis=0)  # (D,)
        sorted_asc = np.argsort(mean_abs)  # lowest magnitude first
        bottom_ranks[ablate] = sorted_asc

    results = {}
    for ablate in DOMAINS:
        if ablate not in bottom_ranks:
            continue
        results[ablate] = {}
        log_fn(f"\n  -- bottom-k magnitude ablate {ablate} --")
        for k in k_values:
            dims = bottom_ranks[ablate][:k].tolist()
            hk = AblationHook(model, dims)
            hk.compute_means(analysis_hs)
            hk.attach()
            row = {}
            for dm in DOMAINS:
                texts = eval_texts_fn(eval_data, dm, max_eval_samples)
                if texts:
                    row[dm] = {"loss": compute_loss_fn(model, tokenizer, texts)}
            hk.detach()
            results[ablate][str(k)] = row
            self_loss = row.get(ablate, {}).get("loss")
            if self_loss is not None:
                log_fn(f"    k={k}: self={self_loss:.4f}")

    return results


# ============================================================
# CLI
# ============================================================

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("analyze", help="Extract cross-task matrix from exp1_sweep.json")
    p1.add_argument("--results-dir", type=Path, required=True)
    p1.add_argument("--k", type=int, nargs="+",
                    default=[1, 2, 5, 10, 20, 50, 100, 200, 500, 1000])
    p1.add_argument("--out", type=Path, default=None)

    p2 = sub.add_parser("adaptive_k",
                         help="Cross-model adaptive k* analysis (ratio-matched k/D, needs 1B + 8B matrices)")
    p2.add_argument("--matrix-1b", type=Path, required=True,
                    help="path to smaller model cross_task_matrix.json (called '1b' by convention)")
    p2.add_argument("--matrix-8b", type=Path, required=True,
                    help="path to larger model cross_task_matrix.json (called '8b' by convention)")
    p2.add_argument("--D-1b", type=int, default=2048, help="hidden dim of smaller model")
    p2.add_argument("--D-8b", type=int, default=4096, help="hidden dim of larger model")
    p2.add_argument("--out", type=Path, default=None,
                    help="optional output for cross-model verdict")

    args = ap.parse_args()

    if args.cmd == "analyze":
        analyze(args.results_dir, args.out, k_values=tuple(args.k))
    elif args.cmd == "adaptive_k":
        adaptive_k_crossmodel(args.matrix_1b, args.matrix_8b, args.out,
                               D_1b=args.D_1b, D_8b=args.D_8b)