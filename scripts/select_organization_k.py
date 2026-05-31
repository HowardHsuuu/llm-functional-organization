#!/usr/bin/env python3
"""Select one substrate size per domain for organization analysis.

The organization figures compare the substrates after causal validation. This
helper chooses the displayed k for each domain from a benchmark-specificity
summary, preferring rows with a positive target effect and cleaner off-target
specificity. A small target-effect guard prevents near-zero self effects from
being selected only because off-target effects are negative. It prints the exact --selected-k value expected by
``brainlike-eval organization``.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


DOMAINS = ("language", "reasoning", "emotion", "tom")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary_csv", type=Path, help="benchmark_specificity_summary.csv")
    parser.add_argument("--method", default="layer_unit_abs_t")
    parser.add_argument("--domains", default=",".join(DOMAINS))
    parser.add_argument(
        "--min-target-drop",
        type=float,
        default=0.1,
        help=(
            "Minimum self-domain margin drop for a non-trivial intervention point. "
            "This prevents a positive IC caused only by negative off-target drops from selecting k."
        ),
    )
    parser.add_argument(
        "--min-accuracy-drop",
        type=float,
        default=0.05,
        help=(
            "Minimum self-domain accuracy drop for a non-trivial intervention point. "
            "A row passes the non-triviality guard if either margin or accuracy drop clears its threshold."
        ),
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Print one line per selected domain before the --selected-k string.",
    )
    parser.add_argument(
        "--allow-fallback",
        action="store_true",
        help=(
            "If a domain has no non-trivial self-domain effect, still select the best fallback k. "
            "Do not use this for multi-model organization summaries."
        ),
    )
    args = parser.parse_args()

    rows = list(csv.DictReader(args.summary_csv.open(newline="", encoding="utf-8")))
    domains = [part.strip() for part in args.domains.split(",") if part.strip()]
    selected = {}

    for domain in domains:
        candidates = [
            row
            for row in rows
            if row.get("method") == args.method
            and row.get("ablate_domain") == domain
            and row.get("eval_domain") == domain
        ]
        if not candidates:
            raise SystemExit(f"No self-domain rows for {domain}/{args.method} in {args.summary_csv}")

        nontrivial = [row for row in candidates if is_nontrivial(row, args.min_target_drop, args.min_accuracy_drop)]
        if nontrivial:
            pool = nontrivial
            status = "SELECT"
        elif args.allow_fallback:
            pool = candidates
            status = "FALLBACK"
        else:
            if args.explain:
                best_skip = max(candidates, key=lambda row: selection_key(row, args.min_target_drop, args.min_accuracy_drop))
                print(
                    "\t".join(
                        [
                            domain,
                            "SKIP",
                            f"best_k={best_skip['k']}",
                            f"target_drop={to_float(best_skip.get('target_drop')):.6g}",
                            f"accuracy_drop={accuracy_drop(best_skip):.6g}",
                            f"ic={to_float(best_skip.get('specificity_ic')):.6g}",
                            "reason=no_nontrivial_target_effect",
                        ]
                    )
                )
            continue

        best = max(pool, key=lambda row: selection_key(row, args.min_target_drop, args.min_accuracy_drop))
        selected[domain] = int(best["k"])
        if args.explain:
            print(
                "\t".join(
                    [
                        domain,
                        status,
                        f"k={best['k']}",
                        f"target_drop={to_float(best.get('target_drop')):.6g}",
                        f"accuracy_drop={accuracy_drop(best):.6g}",
                        f"ic={to_float(best.get('specificity_ic')):.6g}",
                        f"max_specific={best.get('max_specific', '')}",
                        f"mean_specific={best.get('mean_specific', '')}",
                    ]
                )
            )

    if not selected:
        raise SystemExit("No domains passed the non-trivial target-effect guard.")
    print(",".join(f"{domain}={selected[domain]}" for domain in domains if domain in selected))


def selection_key(row: dict[str, str], min_target_drop: float, min_accuracy_drop: float) -> tuple[bool, bool, bool, bool, float, float, float, int]:
    """Rank organization k candidates.

    The first requirement is a non-trivial self-domain effect. Specificity is
    then an organization property, so it is used to choose a cleaner display
    point rather than to decide whether the substrate exists.
    """

    target = to_float(row.get("target_drop"))
    active = truthy(row.get("active")) or target > 0
    nontrivial = is_nontrivial(row, min_target_drop, min_accuracy_drop)
    max_specific = truthy(row.get("max_specific"))
    mean_specific = truthy(row.get("mean_specific"))
    ic = to_float(row.get("specificity_ic"))
    k = int(row.get("k") or 0)
    return (nontrivial, active, max_specific, mean_specific, ic, target, accuracy_drop(row), -k)


def is_nontrivial(row: dict[str, str], min_target_drop: float, min_accuracy_drop: float) -> bool:
    target = to_float(row.get("target_drop"))
    active = truthy(row.get("active")) or target > 0
    return active and (target >= min_target_drop or accuracy_drop(row) >= min_accuracy_drop)


def accuracy_drop(row: dict[str, str]) -> float:
    baseline = to_float(row.get("baseline_accuracy"))
    ablated = to_float(row.get("ablated_accuracy"))
    if baseline == float("-inf") or ablated == float("-inf"):
        return float("-inf")
    return baseline - ablated


def truthy(value: str | None) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def to_float(value: str | None) -> float:
    if value is None or value == "":
        return float("-inf")
    return float(value)


if __name__ == "__main__":
    main()
