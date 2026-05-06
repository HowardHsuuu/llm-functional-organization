from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


DOMAINS = ["language", "reasoning", "emotion", "tom"]
METHODS = ["t_test", "dim"]
METHOD_DIRS = {"t_test": "causal_validation", "dim": "causal_validation_dim"}


def main() -> None:
    args = build_parser().parse_args()
    runs = [parse_run_spec(spec) for spec in args.run]
    rows = []
    for label, path in runs:
        rows.extend(summarize_run(label, Path(path), allow_missing_methods=args.allow_missing_methods))
    if not rows:
        raise ValueError("No control-summary rows were produced. Check --run paths and exp1_sweep.json files.")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(rows, out_dir / "control_run_summary.csv")
    plot_control_summary(rows, out_dir)
    print(f"Wrote control summary to {out_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize real vs null-localizer control runs. Pass runs as label:path, "
            "for example real:outputs/results/Qwen2.5-3B_n500_prontoqa_bigtom."
        )
    )
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="Run spec in label:path form. Repeat for real, shuffled, domain-swap, etc.",
    )
    parser.add_argument("--out-dir", default="paper/figures/control_runs")
    parser.add_argument(
        "--allow-missing-methods",
        action="store_true",
        help="Do not fail when a run is missing a method directory. By default missing methods are treated as errors.",
    )
    return parser


def parse_run_spec(value: str) -> tuple[str, str]:
    if ":" not in value:
        raise ValueError(f"--run must be label:path, got {value!r}")
    label, path = value.split(":", 1)
    label = label.strip()
    path = path.strip()
    if not label:
        raise ValueError(f"--run label is empty in {value!r}")
    if not path:
        raise ValueError(f"--run path is empty in {value!r}")
    return label, path


def summarize_run(label: str, results_dir: Path, *, allow_missing_methods: bool = False) -> list[dict[str, object]]:
    if not results_dir.exists():
        raise FileNotFoundError(f"Run {label!r} results directory does not exist: {results_dir}")
    rows = []
    missing_methods = []
    for method in METHODS:
        exp1_path = results_dir / METHOD_DIRS[method] / "exp1_sweep.json"
        if not exp1_path.exists():
            missing_methods.append(f"{method}:{exp1_path}")
            continue
        exp1 = json.loads(exp1_path.read_text(encoding="utf-8"))
        for domain in DOMAINS:
            best = adaptive_domain_summary(exp1, domain)
            rows.append({"run": label, "results_dir": str(results_dir), "method": method, "domain": domain, **best})
    if missing_methods and not allow_missing_methods:
        raise FileNotFoundError(
            f"Run {label!r} is missing expected causal sweeps: " + "; ".join(missing_methods)
        )
    return rows


def adaptive_domain_summary(exp1: dict, domain: str) -> dict[str, object]:
    if domain not in exp1:
        raise KeyError(f"exp1_sweep.json is missing domain {domain!r}")
    best = None
    for k_text in exp1.get(domain, {}).get("sweep", {}):
        try:
            k = int(k_text)
        except ValueError:
            raise ValueError(f"Non-integer k value for {domain}: {k_text!r}") from None
        self_delta = exp1_delta(exp1, domain, k, kind="self")
        random_delta = exp1_delta(exp1, domain, k, kind="random")
        if self_delta is None or random_delta is None:
            raise ValueError(f"Missing self/random delta for {domain} at k={k}")
        target_effect = self_delta - random_delta
        row = {
            "k_star": k,
            "target_effect": float(target_effect),
            "self_delta": float(self_delta),
            "random_delta": float(random_delta),
        }
        if best is None or row["target_effect"] > best["target_effect"]:
            best = row
    if best is None:
        raise ValueError(f"No valid adaptive-k row found for {domain}")
    return best


def exp1_delta(exp1: dict, domain: str, k: int, *, kind: str) -> float | None:
    baseline = exp1.get(domain, {}).get("baseline", {}).get(domain, {}).get("loss")
    row = exp1.get(domain, {}).get("sweep", {}).get(str(k))
    if baseline is None or row is None:
        return None
    if kind == "self":
        loss = domain_loss(row.get("domain_specific", {}), domain)
        return float(loss - baseline) if loss is not None else None
    losses = [domain_loss(run, domain) for run in row.get("random_runs", [])]
    losses = [loss for loss in losses if loss is not None]
    return float(np.mean(losses) - baseline) if losses else None


def domain_loss(payload: dict, domain: str) -> float | None:
    row = payload.get(domain) if isinstance(payload, dict) else None
    if isinstance(row, dict) and row.get("loss") is not None:
        return float(row["loss"])
    if isinstance(row, (int, float)):
        return float(row)
    return None


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    fields = ["run", "results_dir", "method", "domain", "k_star", "target_effect", "self_delta", "random_delta"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_control_summary(rows: list[dict[str, object]], out_dir: Path) -> None:
    if not rows:
        raise ValueError("Cannot plot control summary with zero rows")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_labels = list(dict.fromkeys(str(row["run"]) for row in rows))
    colors = ["#345995", "#7a8f3a", "#b55d4c", "#6d597a", "#2a9d8f"]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.2), sharey=True)
    for ax, method in zip(axes, METHODS):
        x = np.arange(len(DOMAINS))
        width = 0.78 / max(1, len(run_labels))
        for i, run_label in enumerate(run_labels):
            values = []
            for domain in DOMAINS:
                match = [
                    row for row in rows
                    if row["run"] == run_label and row["method"] == method and row["domain"] == domain
                ]
                values.append(float(match[0]["target_effect"]) if match else np.nan)
            offset = (i - (len(run_labels) - 1) / 2) * width
            ax.bar(x + offset, values, width=width, color=colors[i % len(colors)], alpha=0.82, label=run_label)
        ax.axhline(0, color="#6b7280", lw=0.8)
        ax.set_title(method.replace("_", "-"))
        ax.set_xticks(x)
        ax.set_xticklabels(["Language", "Reasoning", "Emotion", "ToM"], rotation=18, ha="right")
        ax.grid(axis="y", color="#d9dde2", linewidth=0.6, alpha=0.75)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Adaptive target effect")
    axes[1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    fig.savefig(out_dir / "control_run_target_effect.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "control_run_target_effect.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
