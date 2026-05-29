#!/usr/bin/env python3
"""Select one substrate size per domain for organization analysis.

The organization figures compare the substrates after causal validation. This
helper chooses the displayed k for each domain from a benchmark-specificity
summary, preferring rows with a positive target effect and cleaner off-target
specificity. It prints the exact --selected-k value expected by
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
        "--explain",
        action="store_true",
        help="Print one line per selected domain before the --selected-k string.",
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

        best = max(candidates, key=selection_key)
        selected[domain] = int(best["k"])
        if args.explain:
            print(
                "\t".join(
                    [
                        domain,
                        f"k={best['k']}",
                        f"target_drop={to_float(best.get('target_drop')):.6g}",
                        f"ic={to_float(best.get('specificity_ic')):.6g}",
                        f"max_specific={best.get('max_specific', '')}",
                        f"mean_specific={best.get('mean_specific', '')}",
                    ]
                )
            )

    print(",".join(f"{domain}={selected[domain]}" for domain in domains))


def selection_key(row: dict[str, str]) -> tuple[bool, bool, bool, float, float, int]:
    """Rank organization k candidates.

    The first requirement is a causally active self-domain substrate
    (target_drop > 0). Specificity is then an organization property, so it is
    used to choose a cleaner display point rather than to decide whether the
    substrate exists.
    """

    active = truthy(row.get("active")) or to_float(row.get("target_drop")) > 0
    max_specific = truthy(row.get("max_specific"))
    mean_specific = truthy(row.get("mean_specific"))
    ic = to_float(row.get("specificity_ic"))
    target = to_float(row.get("target_drop"))
    k = int(row.get("k") or 0)
    return (active, max_specific, mean_specific, ic, target, -k)


def truthy(value: str | None) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def to_float(value: str | None) -> float:
    if value is None or value == "":
        return float("-inf")
    return float(value)


if __name__ == "__main__":
    main()
