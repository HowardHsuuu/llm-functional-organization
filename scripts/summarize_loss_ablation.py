#!/usr/bin/env python
"""Summarize final-lineage loss-ablation validation.

This is substrate-level evidence only. It does not apply benchmark competence
gates because loss-ablation validation asks whether localized layer-units have a
causal role in domain text processing, not whether the model solves an external
benchmark.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", default="outputs/results")
    parser.add_argument("--subdir", default="loss_ablation")
    parser.add_argument("--output-tsv", default="")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--support-alpha", type=float, default=0.10)
    parser.add_argument("--min-random", type=int, default=20)
    parser.add_argument("--min-effect", type=float, default=0.0)
    args = parser.parse_args()

    rows = summarize_loss_ablation(
        Path(args.results_root),
        subdir=args.subdir,
        alpha=args.alpha,
        support_alpha=args.support_alpha,
        min_random=args.min_random,
        min_effect=args.min_effect,
    )
    fieldnames = [
        "model",
        "domain",
        "method",
        "best_k",
        "baseline_loss",
        "specific_drop",
        "random_drop_mean",
        "validated_effect",
        "random_n",
        "random_p_value",
        "layer_unit_counts",
        "strict_causal_pass",
        "causal_pass",
        "causal_evidence",
        "claim_class",
        "note",
    ]
    _write_table(rows, fieldnames, Path(args.output_tsv) if args.output_tsv else None)


def summarize_loss_ablation(
    results_root: Path,
    *,
    subdir: str,
    alpha: float,
    support_alpha: float,
    min_random: int,
    min_effect: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(results_root.glob(f"*/{subdir}/loss_ablation.json")):
        model = path.parent.parent.name.replace("_n500_prontoqa_bigtom", "")
        payload = _load_json(path)
        for domain, domain_result in payload.get("domains", {}).items():
            for method, method_result in domain_result.get("methods", {}).items():
                best_k, best = _best_loss_row(method_result.get("sweep", {}))
                if best is None:
                    continue
                random_n = int(_finite(best.get("random_n")) or len(best.get("random_runs", [])))
                p_value = _finite(best.get("random_p_value"))
                specific_drop = _finite(best.get("specific_drop"))
                effect = _finite(best.get("validated_effect"))
                strict = (
                    random_n >= min_random
                    and p_value <= alpha
                    and specific_drop > 0
                    and effect > min_effect
                )
                supportive = (
                    random_n >= min_random
                    and p_value <= support_alpha
                    and specific_drop > 0
                    and effect > min_effect
                )
                evidence = "strong" if strict else "supportive" if supportive else "weak"
                rows.append({
                    "model": model,
                    "domain": domain,
                    "method": method,
                    "best_k": best_k,
                    "baseline_loss": _finite(best.get("baseline_loss")),
                    "specific_drop": specific_drop,
                    "random_drop_mean": _finite(best.get("random_drop_mean")),
                    "validated_effect": effect,
                    "random_n": random_n,
                    "random_p_value": p_value,
                    "layer_unit_counts": json.dumps(best.get("layer_unit_counts", {}), sort_keys=True),
                    "strict_causal_pass": strict,
                    "causal_pass": supportive,
                    "causal_evidence": evidence,
                    "claim_class": "loss_validated_substrate" if supportive else "loss_ablation_weak",
                    "note": _note(evidence=evidence, random_n=random_n, min_random=min_random),
                })
    return rows


def _best_loss_row(sweep: dict[str, dict]) -> tuple[str, dict | None]:
    candidates = [
        (str(k), row)
        for k, row in sweep.items()
        if _finite(row.get("specific_drop")) > 0 and _finite(row.get("validated_effect")) > 0
    ]
    if not candidates:
        candidates = [(str(k), row) for k, row in sweep.items()]
    if not candidates:
        return "", None
    return max(candidates, key=lambda item: _finite(item[1].get("validated_effect")))


def _note(*, evidence: str, random_n: int, min_random: int) -> str:
    notes: list[str] = []
    if random_n < min_random:
        notes.append("needs_more_random_controls")
    if evidence == "weak":
        notes.append("causal_weak")
    elif evidence == "supportive":
        notes.append("causal_supportive")
    else:
        notes.append("causal_strong")
    return ",".join(notes)


def _finite(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return 0.0
    return out if math.isfinite(out) else 0.0


def _load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _format_value(value: Any) -> Any:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return "NA" if not math.isfinite(value) else f"{value:.6g}"
    return value


def _write_table(rows: list[dict[str, Any]], fieldnames: list[str], output: Path | None) -> None:
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        f = output.open("w", newline="", encoding="utf-8")
        close = True
    else:
        import sys

        f = sys.stdout
        close = False
    try:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _format_value(row.get(field)) for field in fieldnames})
    finally:
        if close:
            f.close()


if __name__ == "__main__":
    main()
