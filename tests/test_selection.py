import json
from dataclasses import replace

import pytest
from test_workflow import fit, specs

import funcorg as fo
from funcorg.selection import NoEligibleSize


def data():
    a, b = specs()[:2]
    # b ranks a distractor first. Its own behavior relies on the second unit.
    study = fit([a, replace(b, target=["1 1 1", "3 4"])], method="mean_diff", top_k=3)
    development = {
        "a": [fo.Choice("5 1", "1", "3")],
        "b": [fo.Choice("5 3", "3", "5")],
    }
    return study, development


def test_select_k_target_only_and_disjoint(tmp_path):
    study, dev = data()
    tuned = study.select_k(
        dev, candidates=[3, 1, 2], min_effect=2, intervention="zero", n_random=12, seed=3
    )
    assert [len(n.units) for n in tuned.networks.values()] == [1, 2]
    assert "selection" not in study.settings
    assert [len(n.units) for n in study.networks.values()] == [3, 3]
    selection = tuned.settings["selection"]
    assert selection["selected_k"] == {"a": 1, "b": 2}
    assert [r["effect"] for r in selection["curves"]["b"]] == pytest.approx([0, 16, 16])
    result = tuned.validate(intervention="zero", n_random=0)
    saved = json.loads(result.save(tmp_path / "result.json").read_text())
    assert saved["settings"]["selection"] == selection
    assert "5 1" not in json.dumps(saved)
    assert len(saved["comparison"]["pairs"]) == 1
    for include in (True, False):
        with pytest.raises(ValueError, match="development"):
            tuned.validate(dev, include_self=include)
    with pytest.raises(ValueError, match="overlaps"):
        tuned.evaluate({"again": ["5 1"]})
    assert "selection" not in tuned.at_k(1).settings


def test_selection_rejects_invalid_or_uninformative_designs():
    study, dev = data()
    for args, msg in [
        ({"candidates": [2, 4]}, "largest"),
        ({"candidates": [1, 1]}, "two candidate"),
        ({"min_effect": 0}, "positive"),
        ({"min_effect": {"a": 0.2}}, "every network"),
        ({"n_random": 0}, "random control"),
        ({"include_self": False}, "on-task"),
        ({"min_effect": 100}, "No candidate"),
    ]:
        with pytest.raises(ValueError, match=msg):
            study.select_k(dev, **({"candidates": [1, 2], "min_effect": 2} | args))
    dev["a"] = [fo.Choice("1", "1", "3")]
    with pytest.raises(ValueError, match="overlaps"):
        study.select_k(dev, candidates=[1, 2], min_effect=2)


def test_excess_must_clear_threshold_even_when_raw_effect_is_large():
    study, dev = data()
    # A full-width edit is identical to every layer-matched control.
    with pytest.raises(NoEligibleSize, match="No candidate") as err:
        fit(
            [replace(spec, target=study._specs[spec.name].target) for spec in specs()[:2]],
            method="mean_diff",
            top_k=4,
        ).select_k(dev, candidates=[1, 4], min_effect=1, intervention="zero", n_random=3)
    assert "b" in err.value.missing
    assert err.value.curves["b"][-1]["excess"] == 0


def test_transfer_only_uses_identical_retained_pairs():
    a = fo.PromptPair("1", "3", "1", "3")
    b = fo.PromptPair("2", "4", "2", "4")
    c = fo.PromptPair("5", "6 1", "5", "1")
    wrong = fo.PromptPair("5 5", "1 1", "1", "5")
    study = fit(
        [fo.NetworkSpec("a", pairs=[a, wrong, c]), fo.NetworkSpec("b", pairs=[b])],
        top_k=1,
        method="attribution",
        min_both_correct=0.5,
        aligned_only=True,
    )
    with pytest.raises(ValueError, match="include_self=False"):
        study.validate("localizer_pairs")
    options = {
        "intervention": "patch",
        "metric": "both_correct",
        "include_self": False,
        "n_random": 0,
    }
    result = study.validate("localizer_pairs", **options)
    assert result.effects == study.validate({"a": [a], "b": [b]}, **options).effects
    assert result.settings["reuse_localizer_pairs"]
    assert len(result.effects) == 2
    assert all(r["n_items"] == 1 for r in result.effects)
    with pytest.raises(ValueError, match="attribution"):
        fit(top_k=1).validate("localizer_pairs", **options)


def test_domain_effect_is_pooled_over_off_diagonal_only():
    study = fit(top_k=1)
    result = study.validate(intervention="zero", n_random=0)
    for item in result.effects:
        a, b = item["network"], item["task"]
        item["drop"] = 500 if a == b else {("a", "b"): 0.7, ("b", "a"): 0.5}.get((a, b), 0.2)
    expected = result.specificity
    assert expected["within"] == pytest.approx(0.6)
    assert expected["across"] == pytest.approx(0.2)
    assert expected["difference"] == pytest.approx(0.4)
    result.effects = [r for r in result.effects if r["network"] != r["task"]]
    assert result.specificity == expected
    assert result.compare(permutations=5)["domain_stats"]["effect"]["p_greater"] is not None
    result.effects[0]["metric"] = "accuracy"
    assert result.specificity is None
    assert result.compare()["domain_stats"]["jaccard"] is not None


def test_domain_transfer_with_no_extra_corpus():
    tasks = [
        fo.NetworkSpec(name, pairs=[fo.PromptPair(x, y, answer, foil)], domain=domain)
        for name, x, y, answer, foil, domain in [
            ("a", "1", "3", "1", "3", "x"),
            ("b", "0 1", "0 3", "1", "3", "x"),
            ("c", "5", "6", "5", "6", "y"),
        ]
    ]
    study = fit(tasks, method="attribution", top_k=1)
    transfer = study.validate(
        "localizer_pairs", include_self=False, intervention="patch", metric="accuracy", n_random=0
    )
    assert len(transfer.effects) == 6
    assert all(r["network"] != r["task"] for r in transfer.effects)
    assert transfer.specificity["within"] == pytest.approx(1)
    assert transfer.specificity["across"] == pytest.approx(0)


def test_attached_development_items_and_containment(tmp_path):
    original, dev = data()
    attached = [replace(s, development=dev[s.name]) for s in original._specs.values()]
    study = fit(attached, method="mean_diff", top_k=3)
    fixed = study.at_k(2)
    chosen = study.select_k(
        candidates=[3, 1, 2], min_effect=2, intervention="zero", n_random=12, seed=3
    )
    assert study.sizes == {"a": 3, "b": 3}
    assert fixed.sizes == {"a": 2, "b": 2}
    assert chosen.sizes == {"a": 1, "b": 2}
    result = chosen.validate()
    assert result.settings["intervention"] == "zero"
    assert result.settings["n_random"] == 12 and result.settings["seed"] == 4
    (pair,) = result.compare(task_selectivity=True)["pairs"]
    assert (pair["size_a"], pair["size_b"]) == (1, 2)
    assert pair["fraction_of_a_shared"] == 1
    assert pair["fraction_of_b_shared"] == pair["jaccard"] == 0.5
    assert "5 1" not in result.save(tmp_path / "report.json").read_text()
    with pytest.raises(ValueError, match="development"):
        chosen.validate(dev)
    with pytest.raises(fo.NoEligibleSize) as error:
        study.select_k(candidates=[1, 2], min_effect=1000)
    assert set(error.value.missing) == {"a", "b"}
    assert all(len(c) == 2 for c in error.value.curves.values())


def test_missing_development_and_mixed_metrics():
    study, dev = data()
    with pytest.raises(ValueError, match="Missing development.*dev_fraction"):
        study.select_k(candidates=[1, 2], min_effect=0.2)
    with pytest.raises(ValueError, match="per-network"):
        study.select_k({**dev, "b": ["5 3"]}, candidates=[1, 2], min_effect=0.2)


def test_selection_preserves_scoring_options_but_allows_override():
    study, dev = data()
    tune = study.select_k(
        dev,
        candidates=[1, 2, 3],
        min_effect=0.01,
        position="last_prompt",
        metric="margin",
        normalization="mean",
        reference=["2 4"],
        n_random=12,
        seed=3,
    )
    default = tune.validate()
    assert default.settings["reference_size"] == 1
    assert default.settings["normalization"] == "mean"
    assert default.settings["position"] == "last_prompt"
    assert default.settings["metric"] == "margin"
    assert tune.validate(intervention="zero").settings["reference_size"] is None
    assert tune.validate(reference=None).settings["reference_size"] is None


def test_auto_metric_does_not_silently_change_after_selection():
    study, dev = data()
    tuned = study.select_k(
        dev, candidates=[1, 2], min_effect=2, intervention="zero", n_random=12, seed=3
    )
    texts = {"a": ["4 2"], "b": ["4 6"]}
    with pytest.raises(ValueError, match="margin.*mean_logprob"):
        tuned.validate(texts)
    assert tuned.validate(texts, metric="mean_logprob").effects[0]["metric"] == "mean_logprob"
    with pytest.raises(ValueError, match="Analysis.*selection"):
        tuned.validate().compare(analysis={"a": ["5 01"], "b": ["2 6"]})


def test_reserved_test_cannot_be_used_for_development():
    study, dev = data()
    dev["a"] = study._specs["b"].test
    with pytest.raises(ValueError, match="reserved final test"):
        study.select_k(dev, candidates=[1, 2], min_effect=1)
