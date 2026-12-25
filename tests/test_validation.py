"""Regression tests for causal directions, held-out calibration and batching."""

import json
from dataclasses import replace

import pytest
from test_selection import data
from test_workflow import fit, specs

import funcorg as fo


@pytest.mark.parametrize("position", ["last_prompt", "all"])
@pytest.mark.parametrize("metric", ["margin", "accuracy"])
def test_shared_answer_swap_and_directional_restoration(position, metric):
    study = fit(specs()[:2], top_k=4)
    # The clean prompt itself is less likely, but its continuation is more likely.
    shared = {
        "a": [fo.PromptPair("5 1", "3 3", "1")],
        "b": [fo.PromptPair("6 3", "1 1", "3")],
    }
    options = {"n_random": 0, "position": position, "metric": metric}
    swap = study.validate(shared, intervention="patch", **options)
    for row in swap.effects:
        assert row["task_kind"] == "shared"
        assert (row["baseline_accuracy"], row["intervened_accuracy"]) == (1, 0)
        assert row["drop"] == pytest.approx(1 if metric == "accuracy" else 32)
    with pytest.raises(ValueError, match="foil"):
        study.validate(shared, intervention="restore", **options)
    pairs = {k: [replace(items[0], foil="3" if k == "a" else "1")] for k, items in shared.items()}
    patch = study.validate(pairs, intervention="patch", **options)
    restore = study.validate(pairs, intervention="restore", **options)
    for a, b in zip(patch.effects, restore.effects, strict=True):
        assert a["baseline"] == pytest.approx(b["intervened"])
        assert a["intervened"] == pytest.approx(b["baseline"])
        assert a["drop"] > 0 and b["change"] > 0


def test_selection_reserves_calibration_prompts_across_apis():
    study, dev = data()
    reference = ["0    1", "0 3"]
    chosen = study.select_k(
        dev, candidates=[1, 2, 3], min_effect=0.01, reference=reference, n_random=12, seed=3
    )
    for include_self in (True, False):
        with pytest.raises(ValueError, match="reference"):
            chosen.validate(include_self=include_self, intervention="zero")
    with pytest.raises(ValueError, match="overlap"):
        chosen.evaluate({"text": ["0 1"]})
    with pytest.raises(ValueError, match="overlap"):
        chosen.evaluate_pairs({"pair": [fo.PromptPair("6 1", "0 3", "1", "3")]})
    fresh = {"a": [fo.Choice("6 1", "1", "3")], "b": [fo.Choice("6 3", "3", "1")]}
    assert len(chosen.validate(fresh, reference=reference).effects) == 4


@pytest.mark.parametrize("seed,expected", [(None, 43), (3, 4), (2**32 - 1, 0)])
def test_selection_settings_round_trip(tmp_path, seed, expected):
    study = fit(specs()[:2], top_k=3)
    _, dev = data()
    chosen = study.select_k(
        dev,
        candidates=[1, 2, 3],
        min_effect=0.1,
        intervention="steer",
        alpha=0.5,
        **({} if seed is None else {"seed": seed}),
    )
    result = chosen.validate(intervention="zero")
    report = json.loads(result.save(tmp_path / "report.json").read_text())
    assert report["funcorg_version"] == fo.__version__
    opts = report["settings"]["selection"]["development"]
    assert opts["alpha"] == 0.5
    assert opts["seed"] == (42 if seed is None else seed)
    assert report["validation"]["seed"] == expected
    assert report["validation"]["alpha"] is None
    assert chosen.validate(seed=19).settings["seed"] == 19


@pytest.mark.parametrize("position", ["last_prompt", "all"])
@pytest.mark.parametrize(
    "kind,intervention,metric",
    [
        ("choice", "mean", "margin"),
        ("pair", "patch", "both_correct"),
        ("pair", "restore", "margin"),
        ("shared", "patch", "margin"),
    ],
)
def test_batched_scores_match_single_items_with_fewer_forwards(
    kind, intervention, metric, position
):
    study = fit(specs()[:2], top_k=1)
    if kind == "choice":
        items = [
            fo.Choice("6 1", ["1", "2 2"], "3"),
            fo.Choice("6 3", "3 1", "1"),
            fo.Choice("5 6 1", "1", ["2", "3 4"]),
        ]
    else:
        items = [
            fo.PromptPair("6 1", "5 3", "1", "3 1"),
            fo.PromptPair("6 3", "5 1", "3 1", "1"),
            fo.PromptPair("5 6 1", "6 5 3" if position == "all" else "5 3", "1", "3"),
        ]
        if kind == "shared":
            items = [replace(x, foil=None) for x in items]

    def run(size):
        calls = []
        with study.model.register_forward_hook(lambda *_: calls.append(1)):
            result = replace(study, batch_size=size).validate(
                {"a": items, "b": items[::-1]},
                intervention=intervention,
                metric=metric,
                position=position,
                n_random=1,
                normalization="mean",
            )
        return result.effects, len(calls)

    single, slow = run(1)
    batched, fast = run(3)
    assert fast < slow
    for a, b in zip(single, batched, strict=True):
        for key in (
            "baseline",
            "intervened",
            "baseline_accuracy",
            "intervened_accuracy",
            "random_drops",
        ):
            assert a[key] == pytest.approx(b[key])
