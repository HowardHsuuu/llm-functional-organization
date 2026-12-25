import json
from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest
from scipy.stats import spearmanr
from test_study import Tokenizer, ToyLM

import funcorg as fo
from funcorg.organization import _cka, _rsa
from funcorg.statistics import cluster_overlap, compare_models


def specs():
    return [
        fo.NetworkSpec(
            name,
            target=[str(a), f"{a + 1} {a + 1}"],
            control=["0 0", "0 0 0"],
            test=[fo.Choice(f"0 {a}", str(a), ("0", str(b)))],
            analysis=[f"0 0 {i}" for i in (a, b, a + 1, b + 1)],
            domain=domain,
        )
        for name, a, b, domain in [("a", 1, 3, "X"), ("b", 3, 5, "X"), ("c", 5, 1, "Y")]
    ]


def fit(items=None, **kwargs):
    return fo.localize(ToyLM(), Tokenizer(), networks=specs() if items is None else items, **kwargs)


def test_known_effects_and_all_pairs(tmp_path):
    study = fit(top_k=1, pooling="last_token")
    validation = study.validate(intervention="zero", n_random=2)
    assert len(validation.effects) == 9
    for row in validation.effects:
        assert row["chance"] == pytest.approx(1 / 3)
        assert row["baseline_accuracy"] == 1
        assert row["drop"] == pytest.approx(16 if row["network"] == row["task"] else 0, abs=1e-6)
        assert len(row["random_drops"]) == 2
    # All self effects are large, but all transfers are zero.
    assert validation.specificity["difference"] == pytest.approx(0)
    assert validation.specificity["n_within_pairs"] == 1
    assert validation.specificity["n_across_pairs"] == 2
    result = validation.compare(analysis=True, aligned=True, permutations=20)
    assert len(result["pairs"]) == 3
    assert [(r["a"], r["b"]) for r in result["pairs"]] == list(combinations("abc", 2))
    assert result["geometry"]["aligned"]
    assert result["profiles"]["a"]["size"] == 1
    assert result["domain_stats"]["jaccard"]["p_greater"] == 1
    assert result == validation.compare(analysis=True, aligned=True, permutations=20)
    path = validation.save(tmp_path / "output.json", analysis=True)
    report = json.loads(path.read_text())
    assert len(report["comparison"]["pairs"]) == 3
    assert report["effects"] == validation.effects
    assert "0 0 0" not in path.read_text()
    assert "union_cka" not in report["comparison"]["pairs"][0]


def test_different_k_and_reference_mean():
    items = specs()[:2]
    study = fit(items, top_k=3)
    subset = study.at_k({"a": 1, "b": 2})
    assert [len(n.units) for n in subset.networks.values()] == [1, 2]
    assert len(study.networks["a"].units) == 3
    assert len(study.at_k(1).networks["a"].units) == 1
    validation = subset.validate(reference=["2", "2"], n_random=0)
    assert validation.effects[0]["intervened"] == pytest.approx(8)
    assert validation.effects[0]["drop"] == pytest.approx(8)
    assert len(validation.compare()["pairs"]) == 1
    with pytest.raises(ValueError, match="larger"):
        study.at_k(4)
    with pytest.raises(ValueError, match="every network"):
        study.at_k({"a": 1})


def test_attribution_positive_fraction_accuracy_and_source_isolation():
    def task(name, a, b):
        row = fo.PromptPair(a, b, a, b)
        return fo.NetworkSpec(name, pairs=[row], test=[row])

    items = [task("a", "1", "3"), task("b", "2", "4")]
    study = fit(
        items,
        method="attribution",
        fraction=0.75,
        positive_only=True,
        min_both_correct=0.6,
        normalize_attribution=True,
        aligned_only=True,
    )
    assert [len(net.units) for net in study.networks.values()] == [2, 2]
    assert sum(study.networks["a"].scores) == pytest.approx(1)
    assert study.settings["pair_filter"]["a"]["both_correct"] == 1
    with pytest.raises(ValueError, match="overlaps"):
        study.validate()
    for metric in ("both_correct", "accuracy", "normalized_margin"):
        fit_result = study.validate(
            intervention="patch", metric=metric, include_self=False, n_random=1
        )
        assert len(fit_result.effects) == 2
        assert fit_result.effects[0]["baseline"] == 1
        assert fit_result.effects[0]["drop"] == pytest.approx(1)
        assert fit_result.specificity is None
        assert fit_result.compare()["pairs"][0]["a_to_b"] == pytest.approx(1)
    with pytest.raises(ValueError, match="overlaps"):
        study.validate({"a": items[1].test, "b": items[0].test}, include_self=False)
    bad = fo.PromptPair("1", "3", "3", "1")
    with pytest.raises(ValueError, match="insufficient"):
        fit(
            [replace(items[0], pairs=[bad]), items[1]],
            top_k=1,
            method="attribution",
            min_both_correct=0.6,
        )


def test_one_answer_pairs_and_asymmetric_effects():
    first = fo.NetworkSpec(
        "x",
        pairs=[fo.PromptPair("1", "3", "1")],
        method="attribution",
        test=[fo.PromptPair("1 1", "5 3", "1")],
    )
    second = fo.NetworkSpec("y", ["5", "6"], ["0", "0 0"], test=[fo.PromptPair("5 1", "6 3", "1")])
    study = fit([first, second], top_k=1, answer_only=True)
    out = study.validate(intervention="patch", metric="accuracy", n_random=0)
    assert len(out.effects) == 4
    assert all(r["metric"] == "accuracy" for r in out.effects)
    pair = out.compare()["pairs"][0]
    assert pair["a_to_b"] != pair["b_to_a"]


def test_mixed_metrics_and_error_checks():
    a, b = specs()[:2]
    study = fit([replace(a, test=["0 1"]), b], top_k=1)
    result = study.validate(n_random=0)
    assert result.specificity is None
    assert result.effects[0]["metric"] == "mean_logprob"
    with pytest.raises(ValueError, match="at least two"):
        fit([a], top_k=1)
    with pytest.raises(ValueError, match="Unknown preset"):
        fit(["bad", a], top_k=1)
    with pytest.raises(ValueError, match="Duplicate network"):
        fit([a, a], top_k=1)
    with pytest.raises(ValueError, match="fraction"):
        fit(top_k=1, fraction=0.5)
    with pytest.raises(ValueError, match="names"):
        study.validate({"a": ["1 1"]})
    with pytest.raises(ValueError, match="aligned"):
        result.compare(analysis={"a": ["1", "3", "5"], "b": ["1", "3"]}, aligned=True)


def test_analysis_checks_tokenized_inputs_across_all_localizers():
    result = fit(top_k=1).validate(n_random=0)
    tests = {s.name: s.analysis for s in specs()}
    with pytest.raises(ValueError, match="Analysis.*localization"):
        result.compare(analysis={**tests, "b": ["01", "2", "4"]})


def test_geometry_matches_direct_calculations():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(6, 4)), rng.normal(size=(6, 4))
    a, b = x - x.mean(0), y - y.mean(0)
    expected = np.linalg.norm(a.T @ b) ** 2 / (np.linalg.norm(a.T @ a) * np.linalg.norm(b.T @ b))
    assert _cka(x, y) == pytest.approx(expected)
    assert _cka(x, x) == pytest.approx(1)
    dist = 1 - np.corrcoef(np.concatenate([x, y]))
    i, j = np.triu_indices(12, 1)
    assert _rsa({"a": x, "b": y})["rsa_spearman"] == pytest.approx(
        spearmanr(dist[i, j], (i < 6) != (j < 6)).statistic
    )
    assert _cka(x, np.zeros_like(x)) is None


def test_cross_model_statistics_are_name_aligned():
    base = {
        "pairs": [
            {"a": "a", "b": "b", "jaccard": 0.1},
            {"a": "b", "b": "c", "jaccard": 0.3},
            {"a": "a", "b": "c", "jaccard": 0.2},
        ]
    }
    other = {
        "pairs": [
            {"a": "c", "b": "a", "jaccard": 0.3},
            {"a": "b", "b": "a", "jaccard": 0.4},
            {"a": "b", "b": "c", "jaccard": 0.2},
        ]
    }
    comparison = compare_models({"first": base, "second": other})
    assert comparison["agreement"][0]["kendall_tau"] == pytest.approx(-1)
    assert all(row["mean"] == pytest.approx(0.25) for row in comparison["pairs"])
    assert all(row["n_models"] == 2 for row in comparison["pairs"])


def test_knn_clusters_and_permutations():
    labels = {"a": "one", "b": "one", "c": "two", "d": "two"}
    pairs = [
        {"a": a, "b": b, "jaccard": 0.8 if labels[a] == labels[b] else 0.1}
        for a, b in combinations(labels, 2)
    ]
    result = cluster_overlap({"pairs": pairs}, labels, neighbors=1, permutations=19)
    assert result["ari"] == 1
    assert 0 < result["p_greater"] <= 1


def test_presets_and_primary_api(tmp_path, cached_presets):
    from examples.quickstart import tiny_model

    assert set(fo.presets()) == {"language", "multiple_demand", "theory_of_mind"}
    names = ["language", "multiple_demand"]
    specs = [fo.preset(name) for name in names]
    texts = []
    for spec in specs:
        assert len(spec.target) >= 10 and len(spec.control) >= 10
        texts.extend([*spec.target, *spec.control, *spec.analysis])
        for pair in (*spec.test, *spec.pairs):
            texts.extend([pair.clean, pair.corrupted, pair.answer, pair.foil])
    model, tokenizer = tiny_model({"all": texts})
    study = fo.localize(model, tokenizer, networks=names, top_k=5, pooling="hidden_last_token")
    assert study.width == 16
    original = study.validate(
        intervention="mean",
        normalization="mean",
        reference=[text for spec in specs for text in spec.analysis],
        n_random=0,
    )
    assert len(original.effects) == 4
    assert original.compare(analysis=True)["geometry"]["last_layer_rsa"] is not None
    other = fo.preset("multiple_demand", name="arithmetic", method="attribution", top_k=2)
    combined = fo.localize(model, tokenizer, networks=["language", other], site="mlp", top_k=4)
    assert combined.networks["arithmetic"].method == "attribution"
    assert len(combined.networks["arithmetic"].units) == 2
    validation = combined.validate(
        intervention="patch", metric="both_correct", n_random=1, position="last_prompt"
    )
    assert len(validation.effects) == 4
    assert validation.compare()["pairs"][0]["method_b"] == "attribution"
    validation.save(tmp_path / "paired.json")
    assert not any(layer.mlp.c_proj._forward_pre_hooks for layer in model.transformer.h)


def test_reference_data_cannot_contain_test_prompts():
    with pytest.raises(ValueError, match="Reference"):
        fit(top_k=1).validate(reference=["0 1"])


def test_filtered_prompts_still_count_toward_split_check():
    retained = fo.PromptPair("1", "3", "1", "3")
    filtered = fo.PromptPair("5", "2", "2", "5")
    a = fo.NetworkSpec("a", method="attribution", pairs=[retained, filtered], test=[filtered])
    b = specs()[1]
    study = fit([a, b], top_k=1, min_both_correct=0.5)
    assert study.settings["pair_filter"]["a"]["retained"] == 1
    with pytest.raises(ValueError, match="overlaps"):
        study.validate()


def test_paired_test_allows_one_prompt_with_multiple_counterfactuals():
    a, b = specs()[:2]
    items = [fo.PromptPair("1 1", "0 3", "1", "3"), fo.PromptPair("1 1", "0 5", "1", "5")]
    study = fit([replace(a, test=items), b], top_k=1)
    assert study.validate(n_random=0).effects[0]["n_items"] == 2


def test_preset_groups_are_independent_across_size_policies(cached_presets):
    from examples.quickstart import tiny_model, vocabulary

    names = ["language", "multiple_demand"]
    full = [fo.preset(name) for name in names]
    for spec in full:
        no_dev = fo.preset(spec.name, dev_fraction=0)
        assert not no_dev.development
        assert no_dev.test == spec.test and no_dev.analysis == spec.analysis
        assert no_dev.target == spec.target and no_dev.control == spec.control
        assert len(spec.development) == 4
        groups = {}
        for role, ids in spec.provenance["ids"].items():
            for key in ids:
                group = int(key.split("/")[-1]) // 2
                assert groups.setdefault(group, role) == role
        assert len(groups) == 20
    model, tok = tiny_model(vocabulary(*full))
    study = fo.localize(model, tok, networks=names, top_k=4)
    with pytest.raises(fo.NoEligibleSize) as exc:
        study.select_k(candidates=[1, 4], min_effect=2, metric="accuracy", n_random=1)
    assert set(exc.value.curves) == set(names)
    assert all(r["n_items"] == 4 for rows in exc.value.curves.values() for r in rows)


def test_default_patch_handles_variable_length_and_explicit_alignment():
    items = [
        fo.NetworkSpec(
            name,
            pairs=[fo.PromptPair(x, y, x, y)],
            test=[fo.PromptPair("0 " + x, "0 0 " + y, x, y)],
        )
        for name, x, y in [("a", "1", "3"), ("b", "3", "5")]
    ]
    study = fit(items, top_k=1)
    assert all(net.method == "attribution" for net in study.networks.values())
    for edit in ("patch", "restore"):
        res = study.validate(intervention=edit, n_random=0)
        assert res.settings["position"] == "last_prompt"
        assert (
            res.effects
            == study.validate(intervention=edit, position="last_prompt", n_random=0).effects
        )
        with pytest.raises(ValueError, match="aligned"):
            study.validate(intervention=edit, position="all")
    assert study.validate(n_random=0).settings["position"] == "all"
