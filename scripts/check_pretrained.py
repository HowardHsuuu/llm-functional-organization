"""Offline CPU integration check using a local, dense causal LM and its tokenizer."""

import argparse
import json
import math
import platform
from pathlib import Path
from time import perf_counter

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

import funcorg as fo
from funcorg.selection import NoEligibleSize


@torch.no_grad()
def reference_margin(model, tokenizer, items):
    """Compute a separate, unbatched teacher-forcing reference without FuncOrg hooks."""

    def score(prompt, answer):
        prefix = tokenizer.encode(prompt, add_special_tokens=False)
        tail = tokenizer.encode(answer, add_special_tokens=False)
        ids = torch.tensor([prefix + tail])
        labels = ids.clone()
        labels[:, : len(prefix)] = -100
        return -model(input_ids=ids, labels=labels, use_cache=False).loss.item() * len(tail)

    values = [score(x.clean, x.answer) - score(x.clean, x.foil) for x in items]
    return sum(values) / len(values)


def verify(result, path, *, analysis=False):
    """Check the serialized matrix, direction, controls and overlap independently."""
    result.save(path, analysis=True if analysis else None, task_selectivity=True)
    report = json.loads(path.read_text(encoding="utf-8"))
    a, b = report["networks"]
    (pair,) = report["comparison"]["pairs"]
    left, right = (set(map(tuple, net["units"])) for net in report["networks"].values())
    assert pair["jaccard"] == len(left & right) / len(left | right)
    if analysis:
        assert math.isfinite(pair["union_rsa"]["rsa_spearman"])
    cells = {(a, a): "a_to_a", (a, b): "a_to_b", (b, a): "b_to_a", (b, b): "b_to_b"}
    assert len(report["effects"]) == 4
    matrix = result.matrix(adjusted=True)
    sign = 1 if result.settings["direction"] == "drop" else -1
    for row in report["effects"]:
        key = cells.pop((row["network"], row["task"]))
        assert row["n_items"] > 0 and 0 <= row["baseline_accuracy"] <= 1
        controls = row["random_drops"]
        assert len(controls) == result.settings["n_random"]
        raw = sign * (row["baseline"] - row["intervened"])
        adjusted = raw - sign * sum(controls) / len(controls)
        assert math.isclose(matrix[row["network"]][row["task"]], adjusted, abs_tol=1e-9)
        for field, value in (("raw", raw), ("adjusted", adjusted)):
            assert math.isclose(pair["task_selectivity"][field][key], value, abs_tol=1e-9)
    assert any(abs(row["drop"]) > 1e-7 for row in report["effects"])
    print(f"Checked {path.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local checkpoint directory")
    parser.add_argument("--output", type=Path, default=Path("outputs/pretrained"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not args.model.is_dir() or args.threads < 1:
        parser.error("Supply an existing model directory and a positive thread count.")
    start = perf_counter()
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    opts = {"local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(args.model, **opts)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.float32, use_safetensors=True, **opts
        )
        .eval()
        .requires_grad_(False)
    )
    dest = args.output
    dest.mkdir(parents=True, exist_ok=True)
    summary = {
        "python": platform.python_version(),
        "funcorg": fo.__version__,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "model": type(model).__name__,
        "parameters": sum(p.numel() for p in model.parameters()),
        "device": str(model.device),
        "dtype": str(model.dtype),
        "threads": args.threads,
    }
    if args.model.parent.name == "snapshots":
        summary["revision"] = args.model.name
    print(summary, flush=True)

    specs = [fo.preset(name, limit=6) for name in ("language", "multiple_demand")]
    study = fo.localize(model, tokenizer, networks=specs, site="mlp", top_k=8)
    result = study.validate(intervention="mean", metric="margin", n_random=5)
    verify(result, dest / "mean.json", analysis=True)
    for spec in specs:
        name = spec.name
        expected = reference_margin(model, tokenizer, spec.test)
        actual = [r["baseline"] for r in result.effects if r["task"] == name]
        assert all(math.isclose(x, expected, abs_tol=1e-4) for x in actual)
        summary[f"{name}_reference_margin"] = expected

    parts = fo.load_modularity_tasks(
        "subject_verb_agreement", "add_sub_2op_symbolic", dev_fraction=0.2, limit=10, seed=42
    )
    summary["splits"] = [p.manifest for p in parts]
    mixed = fo.localize(model, tokenizer, networks=parts, site="mlp", top_k=128)
    grid = {"candidates": [8, 32, 128], "min_effect": 0.01}
    options = {"position": "last_prompt", "metric": "margin", "n_random": 2}
    summary["adaptive"] = {**grid, **options, "intervention": "zero", "seed": 42}
    try:
        chosen = mixed.select_k(**grid, intervention="zero", **options)
    except NoEligibleSize as exc:
        # A threshold miss is a valid outcome. Keep the predeclared fixed-k checks.
        summary["adaptive"].update(missing=exc.missing, curves=exc.curves)
    else:
        summary["adaptive"].update(selected=chosen.settings["selection"]["selected_k"])
        verify(chosen.validate(), dest / "adaptive.json")
    fixed = mixed.at_k(32)
    for kind in ("patch", "restore", "zero", "steer"):
        extra = {"alpha": 0.5} if kind == "steer" else {}
        result = fixed.validate(intervention=kind, seed=43, **options, **extra)
        verify(result, dest / f"{kind}.json")

    assert all(p.grad is None for p in model.parameters())
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())
    summary["seconds"] = round(perf_counter() - start, 2)
    (dest / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"All checks passed in {summary['seconds']} seconds", flush=True)


if __name__ == "__main__":
    main()
