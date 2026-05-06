from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np


DEFAULT_FRAMEWORK_METRICS = [
    "cka_mean",
    "cka_language_tom",
    "cka_language_reasoning",
    "rsa_target",
    "t_test_target_mean",
    "dim_target_mean",
    "t_test_iou",
    "dim_iou",
]


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    encoding_rows = read_csv(Path(args.encoding_csv))
    metric_rows = read_csv(Path(args.metrics_csv))
    joined = join_rows(
        encoding_rows,
        metric_rows,
        encoding_model_col=args.model_col,
        metric_model_col=args.metric_model_col,
    )
    if not joined:
        raise SystemExit("No models overlapped between encoding CSV and framework metrics CSV.")

    metrics = args.framework_metrics.split(",") if args.framework_metrics else DEFAULT_FRAMEWORK_METRICS
    summary_rows = correlation_summary(joined, args.score_col, metrics)
    write_csv(summary_rows, out_dir / "encoding_framework_comparison.csv")
    write_csv(joined, out_dir / "encoding_framework_joined.csv")
    plot_comparison(joined, args.score_col, metrics, out_dir)
    print(f"Wrote encoding/framework comparison to {out_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare an external fMRI encoding score table against the generated "
            "functional-organization metrics. This script does not create encoding "
            "scores; pass a real CSV with one row per model."
        )
    )
    parser.add_argument("--encoding-csv", required=True, help="CSV with model names and encoding scores.")
    parser.add_argument("--metrics-csv", default="paper/figures/paper_model_metrics.csv")
    parser.add_argument("--out-dir", default="paper/figures/encoding_comparison")
    parser.add_argument("--model-col", default="model", help="Model-name column in the encoding CSV.")
    parser.add_argument("--metric-model-col", default="model", help="Model-name column in the framework metrics CSV.")
    parser.add_argument("--score-col", default="encoding_score", help="Encoding-score column in the encoding CSV.")
    parser.add_argument("--framework-metrics", default=",".join(DEFAULT_FRAMEWORK_METRICS))
    return parser


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def join_rows(
    encoding_rows: list[dict[str, str]],
    metric_rows: list[dict[str, str]],
    *,
    encoding_model_col: str,
    metric_model_col: str,
) -> list[dict[str, str]]:
    metrics_by_model = {normalize_model(row[metric_model_col]): row for row in metric_rows if row.get(metric_model_col)}
    out = []
    for row in encoding_rows:
        key = normalize_model(row.get(encoding_model_col, ""))
        metric_row = metrics_by_model.get(key)
        if not metric_row:
            continue
        merged = dict(metric_row)
        for col, value in row.items():
            merged[f"encoding_{col}" if col in merged else col] = value
        out.append(merged)
    return out


def normalize_model(name: str) -> str:
    return name.strip().replace("_n500_prontoqa_bigtom", "")


def correlation_summary(rows: list[dict[str, str]], score_col: str, metrics: list[str]) -> list[dict[str, object]]:
    out = []
    y = to_float_array([row.get(score_col) for row in rows])
    for metric in metrics:
        x = to_float_array([row.get(metric) for row in rows])
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() < 3:
            out.append({"metric": metric, "n": int(mask.sum()), "pearson_r": "", "spearman_r": ""})
            continue
        out.append(
            {
                "metric": metric,
                "n": int(mask.sum()),
                "pearson_r": pearson(x[mask], y[mask]),
                "spearman_r": pearson(rankdata(x[mask]), rankdata(y[mask])),
            }
        )
    return out


def to_float_array(values: list[object]) -> np.ndarray:
    out = []
    for value in values:
        try:
            out.append(float(value))
        except (TypeError, ValueError):
            out.append(float("nan"))
    return np.asarray(out, dtype=float)


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = x.astype(float)
    y = y.astype(float)
    x = x - x.mean()
    y = y - y.mean()
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(np.dot(x, y) / denom) if denom > 0 else float("nan")


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty_like(values, dtype=float)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        rank = (start + end - 1) / 2.0 + 1.0
        ranks[order[start:end]] = rank
        start = end
    return ranks


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_comparison(rows: list[dict[str, str]], score_col: str, metrics: list[str], out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y = to_float_array([row.get(score_col) for row in rows])
    model_labels = [row.get("model", "") for row in rows]
    metrics = [metric for metric in metrics if np.isfinite(to_float_array([row.get(metric) for row in rows])).sum() >= 3]
    if not metrics:
        return
    n_cols = min(3, len(metrics))
    n_rows = int(math.ceil(len(metrics) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 2.75 * n_rows), squeeze=False)
    for ax, metric in zip(axes.ravel(), metrics):
        x = to_float_array([row.get(metric) for row in rows])
        mask = np.isfinite(x) & np.isfinite(y)
        ax.scatter(x[mask], y[mask], s=22, color="#35688f", alpha=0.8, edgecolor="white", linewidth=0.4)
        for label, xv, yv in zip(model_labels, x, y):
            if np.isfinite(xv) and np.isfinite(yv):
                ax.text(xv, yv, short_model_label(label), fontsize=5.7, alpha=0.75)
        ax.set_xlabel(metric)
        ax.set_ylabel(score_col)
        if mask.sum() >= 3:
            ax.set_title(f"r={pearson(x[mask], y[mask]):.2f}")
        ax.grid(color="#d9dde2", linewidth=0.6, alpha=0.75)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    for ax in axes.ravel()[len(metrics):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "encoding_framework_scatter.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "encoding_framework_scatter.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def short_model_label(name: str) -> str:
    label = normalize_model(name)
    return (
        label.replace("Qwen2.5-", "Q")
        .replace("Llama-3.2-", "L3.2-")
        .replace("Llama-3.1-", "L3.1-")
        .replace("-Instruct", "-I")
    )


if __name__ == "__main__":
    main()
