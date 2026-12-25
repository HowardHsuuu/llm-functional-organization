import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.stats import ttest_ind
from torch import nn

from funcorg import Contrast, Network, PromptPair, Study, localize, localize_pairs
from funcorg.localization import Moments, rank, select
from funcorg.networks import compare
from funcorg.sites import hooks


class Tokenizer:
    pad_token_id = None
    eos_token_id = 6
    padding_side = "left"

    def __call__(self, texts, **kwargs):
        return {"input_ids": [[int(word) for word in text.split()] for text in texts]}


class Block(nn.Module):
    def forward(self, x):
        return x, "cached"


class ToyLM(nn.Module):
    """Each group uses exactly one dimension, with tied input/output weights."""

    def __init__(self):
        super().__init__()
        weights = torch.zeros(7, 4)
        for dim in range(3):
            weights[2 * dim + 1, dim] = 4
            weights[2 * dim + 2, dim] = 2
        self.embeddings = nn.Embedding.from_pretrained(weights)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([Block()])

    def get_input_embeddings(self):
        return self.embeddings

    def forward(self, input_ids, **kwargs):
        x = self.embeddings(input_ids)
        for layer in self.model.layers:
            x, cache = layer(x)
            assert cache == "cached"
        return SimpleNamespace(logits=x @ self.embeddings.weight.T)


GROUPS = {"α": ["1", "2 2"], "bird": ["3", "4 4"], "other": ["5", "6 6"]}
TEST = {"a": ["1 1 1 1", "2 1"], "b": ["3 3 3", "4 3"]}


def fit(**options):
    return localize(ToyLM(), Tokenizer(), GROUPS, top_k=1, **options)


def test_localize_compare_intervene_and_export(tmp_path):
    study = fit(batch_size=2)
    assert isinstance(study, Study)
    assert {k: net.units for k, net in study.networks.items()} == {
        "α": ((0, 0),),
        "bird": ((0, 1),),
        "other": ((0, 2),),
    }
    assert study.networks["α"].controls == ("bird", "other")
    assert study.networks["bird"].layer_counts == {0: 1}
    assert len(study.overlap()) == 3
    assert study.overlap()[0]["intersection"] == 0
    assert study.overlap()[0]["expected_intersection"] == 0.25
    effects = study.evaluate(TEST, n_random=6, seed=4)
    assert len(effects) == 6
    assert effects == study.evaluate(TEST, n_random=6, seed=4)
    assert effects[0]["drop"] > 0
    assert effects[0]["n_predictions"] == 4
    assert effects[0]["excess_drop"] > 0
    assert len(effects[0]["random_drops"]) == 6
    path = study.save(tmp_path / "results" / "study.json", effects=effects)
    doc = json.loads(path.read_text())
    assert doc["effects"] == effects
    assert doc["networks"]["α"]["units"] == [[0, 0]]
    assert doc["overlap"] == study.overlap()
    assert "1 1 1 1" not in path.read_text()


def test_token_weighting_and_padding_are_independent_of_batching():
    study = fit(batch_size=1)
    single = study.evaluate(TEST, n_random=0)
    batched = fit(batch_size=3).evaluate(TEST, n_random=0)
    assert single[0]["random_mean_drop"] is single[0]["excess_drop"] is None
    # A length-4 text contributes three predictions. A length-2 text contributes one.
    logp = study.model(torch.tensor([[1, 2]])).logits[0].log_softmax(-1)
    assert single[0]["baseline"] == pytest.approx(((3 * logp[0, 1] + logp[1, 1]) / 4).item())
    for a, b in zip(single, batched, strict=True):
        for key in ("baseline", "intervened", "drop"):
            assert a[key] == pytest.approx(b[key], abs=1e-6)
    assert study.tokenizer.padding_side == "left"
    assert study.tokenizer.pad_token_id is None


def test_long_text_scores_include_chunk_boundaries_and_ignore_padding():
    study = fit()
    ids = [1, 2, 3] * 45
    texts = [" ".join(map(str, ids)), "3 1"]
    row = study.evaluate({"long": texts}, n_random=0)[0]
    total = 0.0
    for seq in (ids, [3, 1]):
        inputs = torch.tensor([seq])
        logp = study.model(inputs).logits[0, :-1].log_softmax(-1)
        total += logp.gather(1, inputs[0, 1:, None]).sum().item()
    assert row["n_predictions"] == 135
    assert row["baseline"] == pytest.approx(total / 135)


def test_custom_contrast_and_task_use_clean_baseline():
    study = fit(contrasts={"foo": ("bird", "α")})
    assert list(study.networks) == ["foo"]
    assert study.networks["foo"].units == ((0, 1),)
    assert study.overlap() == []

    def reward(model, tokenizer):
        assert not model.training and not torch.is_grad_enabled()
        assert tokenizer is study.tokenizer
        return model(torch.tensor([[3]])).logits[0, 0, 3]

    (row,) = study.evaluate_tasks({"reward": reward}, n_random=0)
    assert row["baseline"] == 16
    assert row["intervened"] == 6  # Contrast-specific mean over four included texts
    assert row["drop"] == 10
    assert study.model.training


def test_hooks_removed_when_inference_or_registration_fails():
    study = fit()
    block = study.model.model.layers[0]
    block.eval()

    def fail_when_ablated(model, tokenizer):
        if block._forward_hooks:
            raise RuntimeError("scorer failed")
        return 1.0

    with pytest.raises(RuntimeError, match="scorer failed"):
        study.evaluate_tasks({"bad": fail_when_ablated})
    assert not block._forward_hooks
    assert not block.training and study.model.training
    invalid = hooks(study.model, "residual", lambda i, x: None, [0, 5])
    with pytest.raises(ValueError, match="invalid layer"), invalid:
        pytest.fail("invalid layer was accepted")
    assert not block._forward_hooks
    with pytest.raises(RuntimeError, match="interrupted"), study.intervene("α") as model:
        assert model(torch.tensor([[1]])).logits[0, 0, 1] == 4
        raise RuntimeError("interrupted")
    assert not block._forward_hooks
    assert study.model(torch.tensor([[1]])).logits[0, 0, 1] == 16
    with pytest.raises(IndexError):
        localize(study.model, Tokenizer(), {"a": ["1", "2"], "b": ["3", "9"]}, top_k=1)
    assert not block._forward_hooks
    assert not block.training and study.model.training


def test_nontrivial_overlap_conditions_on_layer_counts():
    a = Network("a", "a", ("b",), ((0, 0), (1, 1)), (3, 2))
    b = Network("b", "b", ("a",), ((0, 0), (0, 1), (1, 2)), (4, 3, 2))
    pair = compare(a, b, 6)
    assert pair["jaccard"] == 0.25
    assert pair["dice"] == 0.4
    assert pair["expected_intersection"] == 0.5


def test_positive_dim_uses_the_budget_for_positive_units():
    scores = np.array([[-9.0, 5.0, 3.0, 0.0]])
    assert rank("x", "a", ("b",), scores, "dim", 2).scores == (-9.0, 5.0)
    positive = rank("x", "a", ("b",), scores, "dim", 2, positive_only=True)
    assert positive.scores == (5.0, 3.0)


@pytest.mark.parametrize("method", ["signed_t", "abs_t", "dim"])
def test_streaming_ranking_matches_vectorized_scores(method):
    rng = np.random.default_rng(8)
    a, b, c = (rng.normal(size=(n, 3, 5)) for n in (7, 4, 8))
    groups = {
        "x": Moments.batch(a[:2]).merge(Moments.batch(a[2:])),
        "y": Moments.batch(b),
        "z": Moments.batch(c),
    }
    net, _ = select(groups, "x", Contrast("x", ("y", "z"), method), 15)
    control = np.concatenate([b, c])
    if method == "dim":
        expected = a.mean(0) - control.mean(0)
    else:
        transform = np.abs if method == "abs_t" else np.asarray
        expected = ttest_ind(transform(a), transform(control), axis=0, equal_var=False).statistic
    np.testing.assert_allclose(net.scores, [expected[unit] for unit in net.units])
    assert net.units[0] == np.unravel_index(
        (np.abs(expected) if method == "dim" else expected).argmax(), expected.shape
    )


@pytest.mark.parametrize(
    "groups, error",
    [
        ({"a": ["1"]}, "at least two corpus"),
        ({"a": "12", "b": ["3", "4"]}, "sequence"),
        ({"a": ["1", "2"], "b": ["3", ""]}, "blank"),
        ({"a": ["1"], "b": ["3", "4"]}, "two texts"),
        ({"a": ["1", "2"], "b": ["3", "01"]}, "Duplicate"),
    ],
)
def test_reject_malformed_corpora(groups, error):
    with pytest.raises(ValueError, match=error):
        localize(ToyLM(), Tokenizer(), groups, top_k=1)


def test_invalid_parameters_and_leakage():
    with pytest.raises(ValueError, match="known corpus"):
        fit(contrasts={"bad": ("bird", "unknown")})
    with pytest.raises(ValueError, match="tokens"):
        fit(max_length=1)
    with pytest.raises(ValueError, match="top_k"):
        localize(ToyLM(), Tokenizer(), GROUPS, top_k=5)
    study = fit()
    with pytest.raises(ValueError, match="overlaps"):
        study.evaluate({"leak": ["2 02"]})
    with pytest.raises(ValueError, match="tokens"):
        study.evaluate({"bad": ["1"]})
    with pytest.raises(ValueError, match="n_random"):
        study.evaluate(TEST, n_random=-1)
    with pytest.raises(ValueError, match="Non-finite"):
        study.evaluate_tasks({"bad": lambda model, tokenizer: float("nan")})


def test_mixed_plans_use_specific_controls_and_skip_unused_groups():
    study = localize(
        ToyLM(),
        Tokenizer(),
        {**GROUPS, "unused": ["100"]},
        contrasts={
            "direction": Contrast("α", ("bird", "other"), "mean_diff"),
            "magnitude": Contrast("α", "bird", "abs_t"),
            "signed": Contrast("bird", "α", "signed_t"),
            "absolute": Contrast("bird", "α", "dim"),
        },
        top_k=1,
    )
    assert len(study.overlap()) == 6
    assert "unused" not in study.group_sizes
    assert study.networks["direction"].scores == (3.0,)
    assert study.networks["signed"].units == ((0, 1),)
    assert study.networks["absolute"].scores == (-3.0,)
    assert study.networks["magnitude"].scores == pytest.approx((3.0,))
    assert study.networks["direction"].controls == ("bird", "other")
    with pytest.raises(ValueError, match="distinct"):
        fit(contrasts={"bad": Contrast("α", ("bird", "bird"))})


@pytest.mark.parametrize(
    ("mode", "alpha", "expected"),
    [("zero", 1, 0), ("steer", 0, 16), ("steer", 1, 28), ("steer", -1, 4)],
)
def test_interventions_use_signed_contrast_and_strength(mode, alpha, expected):
    study = fit(contrasts={"a": ("α", "bird")})

    def reward(model, tokenizer):
        return model(torch.tensor([[1]])).logits[0, 0, 1]

    (row,) = study.evaluate_tasks({"same": reward}, intervention=mode, alpha=alpha, n_random=2)
    assert row["baseline"] == 16
    assert row["intervened"] == expected
    assert row["change"] == expected - 16
    assert len(row["random_drops"]) == 2
    assert reward(study.model, study.tokenizer) == 16


def test_attribution_matches_exact_patch_for_linear_decoder_and_frozen_weights():
    model = ToyLM()
    pairs = {"task": [PromptPair("1", "3", "1", "3")]}
    study = localize_pairs(model, Tokenizer(), pairs, top_k=2, site="residual")
    network = study.networks["task"]
    assert set(network.units) == {(0, 0), (0, 1)}
    assert network.scores == pytest.approx([16, 16], abs=1e-5)
    assert model.training
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    test = {"other": [PromptPair("5 1", "1 1 3", "1", "3")]}
    (patch,) = study.evaluate_pairs(test, intervention="patch", n_random=2)
    (restore,) = study.evaluate_pairs(test, intervention="restore", n_random=2)
    assert patch["baseline"] == pytest.approx(16)
    assert patch["intervened"] == pytest.approx(-16)
    assert restore["baseline"] == pytest.approx(-16)
    assert restore["change"] == pytest.approx(sum(network.scores))
    assert patch["drop"] == restore["change"]
    assert patch["random_drops"] == pytest.approx([-v for v in restore["random_drops"]])
    assert not model.model.layers[0]._forward_hooks
    with pytest.raises(ValueError, match="overlaps"):
        study.evaluate_pairs(pairs)
    with pytest.raises(ValueError, match="overlaps"):
        study.evaluate_pairs({"x": [PromptPair("2 3", "01", "1", "2")]})
    with pytest.raises(ValueError, match="evaluate_pairs"):
        study.evaluate(TEST, intervention="patch")


def test_patch_edits_only_last_prompt_position_and_scores_full_sequences():
    study = fit(contrasts={"a": ("α", "bird")})
    (row,) = study.evaluate_pairs({"task": [PromptPair("1 1", "5 5 3", "1 1", "3")]}, n_random=0)
    # Only coordinate zero is patched to zero. The second answer token
    # still sees the original embedding for the first answer token.
    later = study.model(torch.tensor([[1]])).logits[0, 0].log_softmax(-1)[1].item()
    assert row["baseline"] == pytest.approx(16 + later)
    assert row["intervened"] == pytest.approx(later, abs=1e-6)
    assert row["drop"] == pytest.approx(16)


def test_pair_validation_and_grad_mode():
    study = fit()
    with pytest.raises(ValueError, match="differ"):
        study.evaluate_pairs({"bad": [PromptPair("2 3", "4 5", "1", "01")]})
    with pytest.raises(ValueError, match="overlaps"):
        study.evaluate_pairs({"bad": [PromptPair("2 2", "4 5", "1", "2")]})
    with pytest.raises(ValueError, match="inference_mode"), torch.inference_mode():
        localize_pairs(ToyLM(), Tokenizer(), {}, site="residual", top_k=1)
    with pytest.raises(ValueError, match="site"):
        fit(site="invalid")
    with pytest.raises(ValueError, match="alpha"):
        study.evaluate(TEST, intervention="mean", alpha=3)


def test_all_position_patching_preserves_answer_alignment_and_matches_donor():
    study = localize(ToyLM(), Tokenizer(), GROUPS, top_k=4, contrasts={"a": ("α", "bird")})
    prompts = {"x": [PromptPair("1 1", "5 3", "1 2", "3")]}
    (patch,) = study.evaluate_pairs(prompts, position="all", n_random=0)
    (restore,) = study.evaluate_pairs(prompts, intervention="restore", position="all", n_random=0)
    assert patch["position"] == "all"
    assert patch["baseline"] == pytest.approx(restore["intervened"])
    assert patch["intervened"] == pytest.approx(restore["baseline"])
    with pytest.raises(ValueError, match="aligned"):
        study.evaluate_pairs({"x": [PromptPair("1 1", "5 5 3", "1", "3")]}, position="all")


def test_overlap_between_localization_methods_checks_coordinate_system():
    model = ToyLM()
    a = localize(model, Tokenizer(), GROUPS, top_k=1)
    b = localize_pairs(
        model, Tokenizer(), {"x": [PromptPair("1", "3", "1", "3")]}, site="residual", top_k=2
    )
    results = a.overlap(b)
    assert len(results) == 3
    assert [pair["intersection"] for pair in results] == [1, 1, 0]
    assert results[0]["method_b"] == "attribution"
    with pytest.raises(ValueError, match="same model"):
        a.overlap(fit())
