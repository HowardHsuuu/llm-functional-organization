#!/usr/bin/env python
"""Summarize benchmark-ablation evidence for paper analyses.

The summary separates three questions without making competence a veto on
localized causal evidence:

1. Does the localized ablation hurt behavior more than matched random controls?
2. Does the model have usable benchmark competence for a behavior-level claim?
3. Does the benchmark/localizer pairing carry an audit caveat?

Positive causal evidence supports a domain-related substrate. Benchmark
competence upgrades that substrate to a behavior-validated network. Scope
caveats are reported explicitly instead of silently deleting the row.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


DEFAULT_MIN_ACCURACY = {
    "language": 0.60,
    "reasoning": 0.60,
    "emotion": 0.30,
    "tom": 0.60,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", default="outputs/results")
    parser.add_argument("--subdir", default="benchmark_ablation")
    parser.add_argument("--output-tsv", default="")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--support-alpha", type=float, default=0.10)
    parser.add_argument("--min-random", type=int, default=20)
    parser.add_argument("--min-effect", type=float, default=0.0)
    parser.add_argument(
        "--min-accuracy",
        default=",".join(f"{domain}:{value}" for domain, value in DEFAULT_MIN_ACCURACY.items()),
        help="Comma-separated domain:min_accuracy overrides.",
    )
    args = parser.parse_args()

    min_accuracy = _parse_domain_thresholds(args.min_accuracy)
    rows = summarize_gate(
        Path(args.results_root),
        subdir=args.subdir,
        alpha=args.alpha,
        support_alpha=args.support_alpha,
        min_random=args.min_random,
        min_effect=args.min_effect,
        min_accuracy=min_accuracy,
    )
    fieldnames = [
        "model",
        "domain",
        "method",
        "best_k",
        "baseline_accuracy",
        "baseline_mean_margin",
        "specific_drop",
        "random_drop_mean",
        "validated_effect",
        "random_n",
        "random_p_value",
        "layer_unit_counts",
        "validation_scope",
        "exact_prompt_overlap",
        "raw_text_overlap",
        "semantic_key_overlap",
        "competence_pass",
        "scope_pass",
        "strict_causal_pass",
        "causal_pass",
        "causal_evidence",
        "competence_tier",
        "scope_caveat",
        "behavior_validated",
        "substrate_pass",
        "claim_class",
        "primary_pass",
        "note",
    ]
    _write_table(rows, fieldnames, Path(args.output_tsv) if args.output_tsv else None)


def summarize_gate(
    results_root: Path,
    *,
    subdir: str,
    alpha: float,
    min_random: int,
    min_effect: float,
    min_accuracy: dict[str, float],
    support_alpha: float = 0.10,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for summary_path in sorted(results_root.glob(f"*/{subdir}/benchmark_ablation.json")):
        model = summary_path.parent.parent.name.replace("_n500_prontoqa_bigtom", "")
        payload = _load_json(summary_path)
        for domain, domain_result in payload.get("domains", {}).items():
            audit = domain_result.get("overlap_audit", {})
            for method, method_result in domain_result.get("methods", {}).items():
                best_k, best_row = _best_causal_row(method_result.get("sweep", {}))
                if best_row is None:
                    continue
                baseline_accuracy = _finite(best_row.get("baseline_accuracy"))
                random_n = int(_finite(best_row.get("random_n")) or len(best_row.get("random_runs", [])))
                random_p_value = _random_p_value(best_row)
                specific_drop = _finite(best_row.get("specific_drop"))
                validated_effect = _finite(best_row.get("validated_effect"))
                competence_pass = baseline_accuracy >= min_accuracy.get(domain, 0.60)
                competence_tier = _competence_tier(domain, baseline_accuracy, min_accuracy)
                scope_pass = _scope_pass(audit)
                strict_causal_pass = (
                    random_n >= min_random
                    and random_p_value <= alpha
                    and specific_drop > 0
                    and validated_effect > min_effect
                )
                causal_pass = (
                    random_n >= min_random
                    and random_p_value <= support_alpha
                    and specific_drop > 0
                    and validated_effect > min_effect
                )
                causal_evidence = "strong" if strict_causal_pass else "supportive" if causal_pass else "weak"
                behavior_validated = competence_pass and causal_pass
                substrate_pass = causal_pass
                scope_caveat = not scope_pass
                claim_class = _claim_class(
                    behavior_validated=behavior_validated,
                    substrate_pass=substrate_pass,
                    competence_pass=competence_pass,
                )
                note = _note(
                    claim_class=claim_class,
                    competence_tier=competence_tier,
                    scope_caveat=scope_caveat,
                    causal_evidence=causal_evidence,
                    random_n=random_n,
                    min_random=min_random,
                )
                out.append({
                    "model": model,
                    "domain": domain,
                    "method": method,
                    "best_k": best_k,
                    "baseline_accuracy": baseline_accuracy,
                    "baseline_mean_margin": _finite(best_row.get("baseline_mean_margin")),
                    "specific_drop": specific_drop,
                    "random_drop_mean": _finite(best_row.get("random_drop_mean")),
                    "validated_effect": validated_effect,
                    "random_n": random_n,
                    "random_p_value": random_p_value,
                    "layer_unit_counts": json.dumps(best_row.get("layer_unit_counts", {}), sort_keys=True),
                    "validation_scope": audit.get("validation_scope", domain_result.get("validation_scope", "")),
                    "exact_prompt_overlap": int(audit.get("exact_prompt_overlap", best_row.get("exact_prompt_overlap", 0)) or 0),
                    "raw_text_overlap": int(audit.get("raw_text_overlap", best_row.get("raw_text_overlap", 0)) or 0),
                    "semantic_key_overlap": int(audit.get("semantic_key_overlap", best_row.get("semantic_key_overlap", 0)) or 0),
                    "competence_pass": competence_pass,
                    "scope_pass": scope_pass,
                    "strict_causal_pass": strict_causal_pass,
                    "causal_pass": causal_pass,
                    "causal_evidence": causal_evidence,
                    "competence_tier": competence_tier,
                    "scope_caveat": scope_caveat,
                    "behavior_validated": behavior_validated,
                    "substrate_pass": substrate_pass,
                    "claim_class": claim_class,
                    "primary_pass": behavior_validated,
                    "note": note,
                })
    return out


def _best_causal_row(sweep: dict[str, dict]) -> tuple[str, dict | None]:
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


def _random_p_value(row: dict) -> float:
    if row.get("random_p_value") is not None:
        return _finite(row.get("random_p_value"))
    random_runs = row.get("random_runs", [])
    specific_drop = _finite(row.get("specific_drop"))
    random_drops = [_finite(run.get("drop")) for run in random_runs]
    if not random_drops:
        return 1.0
    return float((1 + sum(drop >= specific_drop for drop in random_drops)) / (len(random_drops) + 1))


def _scope_pass(audit: dict) -> bool:
    scope = str(audit.get("validation_scope", ""))
    if "warning" in scope:
        return False
    return (
        int(audit.get("exact_prompt_overlap", 0) or 0) == 0
        and int(audit.get("raw_text_overlap", 0) or 0) == 0
        and int(audit.get("semantic_key_overlap", 0) or 0) == 0
    )


def _competence_tier(domain: str, accuracy: float, min_accuracy: dict[str, float]) -> str:
    if accuracy >= min_accuracy.get(domain, 0.60):
        return "competent"
    chance = 0.25 if domain == "emotion" else 0.50
    return "marginal" if accuracy >= chance else "non_competent"


def _claim_class(
    *,
    behavior_validated: bool,
    substrate_pass: bool,
    competence_pass: bool,
) -> str:
    if behavior_validated:
        return "behavior_validated_network"
    if substrate_pass:
        return "causally_active_substrate"
    if competence_pass:
        return "behavior_only_causal_weak"
    return "weak_or_no_clear_evidence"


def _note(
    *,
    claim_class: str,
    competence_tier: str,
    scope_caveat: bool,
    causal_evidence: str,
    random_n: int,
    min_random: int,
) -> str:
    notes = [claim_class]
    if competence_tier != "competent":
        notes.append(f"competence_{competence_tier}")
    if scope_caveat:
        notes.append("scope_caveat")
    if random_n < min_random:
        notes.append("needs_more_random_controls")
    elif causal_evidence == "weak":
        notes.append("causal_weak")
    elif causal_evidence == "supportive":
        notes.append("causal_supportive")
    return ",".join(notes)


def _parse_domain_thresholds(value: str) -> dict[str, float]:
    out = dict(DEFAULT_MIN_ACCURACY)
    if not value:
        return out
    for item in value.split(","):
        if not item.strip():
            continue
        if ":" not in item:
            raise ValueError(f"Invalid --min-accuracy item {item!r}; expected domain:value.")
        domain, threshold = item.split(":", 1)
        out[domain.strip()] = float(threshold)
    return out


def _write_table(rows: list[dict[str, Any]], fieldnames: list[str], output_tsv: Path | None) -> None:
    target = output_tsv.open("w", newline="", encoding="utf-8") if output_tsv else None
    try:
        sink = target if target is not None else None
        writer = csv.DictWriter(sink or _StdoutProxy(), fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _format_value(row.get(field)) for field in fieldnames})
    finally:
        if target is not None:
            target.close()


class _StdoutProxy:
    def write(self, value: str) -> int:
        print(value, end="")
        return len(value)


def _format_value(value: Any) -> Any:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return "NA" if not math.isfinite(value) else f"{value:.6g}"
    return value


def _finite(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return 0.0
    return out if math.isfinite(out) else 0.0


def _load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    main()
