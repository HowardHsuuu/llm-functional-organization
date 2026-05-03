from __future__ import annotations

from pathlib import Path

import numpy as np

from brainlike_eval.data.loaders import CATEGORIES
from brainlike_eval.io import load_json


def summarize_run(results_dir: str | Path) -> dict:
    results_dir = Path(results_dir)
    out: dict = {"results_dir": str(results_dir)}

    phase1_path = results_dir / "phase1_localization.json"
    if phase1_path.exists():
        phase1 = load_json(phase1_path)
        out["phase1_peaks"] = _phase1_peaks(phase1)
        out["phase1_dim_peaks"] = _phase1_dim_peaks(phase1)

    phase2_path = results_dir / "phase2_geometry.json"
    if phase2_path.exists():
        phase2 = load_json(phase2_path)
        out["pairwise_cka"] = phase2.get("pairwise_cka", {})
        out["compactness"] = phase2.get("compactness", {})

    phase3_path = results_dir / "phase3_rsa.json"
    if phase3_path.exists():
        rsa = load_json(phase3_path)
        out["rsa_target"] = rsa.get("target_layer", {})
        out["rsa_best_layer"] = _best_rsa_layer(rsa)

    causal_methods = {}
    for method, causal_dir in _causal_dirs(results_dir).items():
        method_summary = {}
        exp1_path = causal_dir / "exp1_sweep.json"
        if exp1_path.exists():
            method_summary["ablation_self_vs_random"] = _ablation_self_vs_random(load_json(exp1_path))
        cross_path = causal_dir / "cross_task_matrix.json"
        if cross_path.exists():
            method_summary["interaction_contrast"] = _interaction_contrast(load_json(cross_path))
        if method_summary:
            causal_methods[method] = method_summary
    if causal_methods:
        out["phase4_causal"] = causal_methods
        if "t_test" in causal_methods:
            out.update(causal_methods["t_test"])

    return out


def _phase1_peaks(phase1: dict) -> dict:
    peaks = {}
    for domain, info in phase1.get("per_layer", {}).items():
        layers = info.get("layers", [])
        values = [row.get("mean_abs_t", 0.0) for row in layers]
        if not values:
            continue
        peak = int(max(range(len(values)), key=lambda idx: values[idx]))
        peaks[domain] = {
            "peak_layer": peak,
            "peak_mean_abs_t": float(values[peak]),
        }
    return peaks


def _phase1_dim_peaks(phase1: dict) -> dict:
    peaks = {}
    for domain, info in phase1.get("per_layer_dim", {}).items():
        layers = info.get("layers", [])
        values = [row.get("mean_abs_diff", 0.0) for row in layers]
        if not values:
            continue
        peak = int(max(range(len(values)), key=lambda idx: values[idx]))
        peaks[domain] = {
            "peak_layer": peak,
            "peak_mean_abs_diff": float(values[peak]),
        }
    return peaks


def _causal_dirs(results_dir: Path) -> dict[str, Path]:
    dirs = {}
    root = results_dir / "causal_validation"
    if root.exists():
        dirs["t_test"] = root
    for path in sorted(results_dir.glob("causal_validation_*")):
        if path.is_dir():
            dirs[path.name.replace("causal_validation_", "", 1)] = path
    return dirs


def _best_rsa_layer(rsa: dict) -> dict:
    rows = rsa.get("layerwise", [])
    if not rows:
        return {}
    best = max(rows, key=lambda row: row.get("rsa_spearman", float("-inf")))
    return {
        "layer": int(best["layer"]),
        "rsa_spearman": float(best["rsa_spearman"]),
        "between_minus_within": float(best.get("between_minus_within", 0.0)),
    }


def _ablation_self_vs_random(exp1: dict) -> dict:
    out = {}
    for domain, payload in exp1.items():
        baseline = payload.get("baseline", {}).get(domain, {}).get("loss")
        if baseline is None:
            continue
        rows = {}
        for k, row in payload.get("sweep", {}).items():
            self_loss = row.get("domain_specific", {}).get(domain, {}).get("loss")
            random_losses = [
                run.get(domain, {}).get("loss")
                for run in row.get("random_runs", [])
                if run.get(domain, {}).get("loss") is not None
            ]
            if self_loss is None:
                continue
            random_mean = float(np.mean(random_losses)) if random_losses else None
            rows[str(k)] = {
                "self_delta": float(self_loss - baseline),
                "random_delta": None if random_mean is None else float(random_mean - baseline),
                "self_minus_random": None if random_mean is None else float(self_loss - random_mean),
            }
        out[domain] = {
            "baseline_loss": float(baseline),
            "by_k": rows,
        }
    return out


def _interaction_contrast(cross_task: dict) -> dict:
    rows = {}
    for k in cross_task.get("available_k", []):
        matrix = cross_task.get("matrices", {}).get(str(k), {})
        rows[str(k)] = {
            "IC": matrix.get("IC", {}),
            "IC_pvalue_permutation": matrix.get("IC_pvalue_permutation", {}),
            "IC_ci95": matrix.get("IC_ci95", {}),
            "specificity_score": matrix.get("specificity_score", {}),
        }
    return rows


def format_summary(summary: dict) -> str:
    lines = [f"Results: {summary['results_dir']}"]

    peaks = summary.get("phase1_peaks")
    if peaks:
        lines.append("\nPhase 1 Peaks: t-test")
        for domain in CATEGORIES:
            row = peaks.get(domain)
            if row:
                lines.append(
                    f"  {domain:10s} layer={row['peak_layer']:>2d} "
                    f"mean_abs_t={row['peak_mean_abs_t']:.3f}"
                )
    dim_peaks = summary.get("phase1_dim_peaks")
    if dim_peaks:
        lines.append("\nPhase 1 Peaks: DIM")
        for domain in CATEGORIES:
            row = dim_peaks.get(domain)
            if row:
                lines.append(
                    f"  {domain:10s} layer={row['peak_layer']:>2d} "
                    f"mean_abs_diff={row['peak_mean_abs_diff']:.4f}"
                )

    cka = summary.get("pairwise_cka")
    if cka:
        lines.append("\nPhase 2 Pairwise CKA")
        for key, value in sorted(cka.items()):
            lines.append(f"  {key:28s} {float(value):.4f}")

    compactness = summary.get("compactness")
    if compactness:
        lines.append("\nPhase 2 Compactness")
        for domain in CATEGORIES:
            if domain in compactness:
                lines.append(f"  {domain:10s} {float(compactness[domain]):.4f}")

    rsa = summary.get("rsa_target")
    if rsa:
        lines.append("\nPhase 3 RSA Target")
        lines.append(
            f"  layer={int(rsa.get('layer', -1))} "
            f"rho={float(rsa.get('rsa_spearman', 0.0)):.4f} "
            f"p={_fmt_optional(rsa.get('p_value_greater'))} "
            f"between-within={float(rsa.get('between_minus_within', 0.0)):.4f}"
        )
    best_rsa = summary.get("rsa_best_layer")
    if best_rsa:
        lines.append(
            f"  best_layer={best_rsa['layer']} "
            f"best_rho={best_rsa['rsa_spearman']:.4f}"
        )

    for method, causal in summary.get("phase4_causal", {"t_test": summary}).items():
        ablation = causal.get("ablation_self_vs_random")
        if ablation:
            lines.append(
                f"\nPhase 4 Ablation ({method}): "
                "self_delta / random_delta / self-minus-random"
            )
            _append_ablation(lines, ablation)

        ic = causal.get("interaction_contrast")
        if ic:
            lines.append(f"\nPhase 4 Interaction Contrast ({method})")
            _append_interaction_contrast(lines, ic)

    return "\n".join(lines)


def _append_ablation(lines: list[str], ablation: dict) -> None:
    for domain in CATEGORIES:
        payload = ablation.get(domain)
        if not payload:
            continue
        lines.append(f"  {domain} baseline={payload['baseline_loss']:.4f}")
        for k in sorted(payload["by_k"], key=lambda x: int(x)):
            row = payload["by_k"][k]
            lines.append(
                f"    k={int(k):4d} "
                f"self={row['self_delta']:.4f} "
                f"random={_fmt_optional(row['random_delta'])} "
                f"self-random={_fmt_optional(row['self_minus_random'])}"
            )


def _append_interaction_contrast(lines: list[str], ic: dict) -> None:
    for k in sorted(ic, key=lambda x: int(x)):
        lines.append(f"  k={int(k)}")
        row = ic[k]
        for domain in CATEGORIES:
            value = row.get("IC", {}).get(domain)
            pvalue = row.get("IC_pvalue_permutation", {}).get(domain)
            ci = row.get("IC_ci95", {}).get(domain)
            ci_text = "" if ci is None else f" ci=[{ci[0]:.4f}, {ci[1]:.4f}]"
            lines.append(
                f"    {domain:10s} IC={_fmt_optional(value)} "
                f"p={_fmt_optional(pvalue)}{ci_text}"
            )


def _fmt_optional(value: object) -> str:
    if value is None:
        return "None"
    return f"{float(value):.4f}"
