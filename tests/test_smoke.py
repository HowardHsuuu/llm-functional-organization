import numpy as np
import pytest
import torch

from brainlike_eval.cli import (
    _framework_validation_names,
    _hidden_state_cache_complete,
    _selected_k_map,
)
from brainlike_eval.models.hidden_states import (
    TextProcessorAdapter,
    infer_model_loader,
    load_model_and_tokenizer,
)
from brainlike_eval.phases.benchmark_steering import (
    _steering_specificity_metrics,
    run_benchmark_steering_validation,
)
from brainlike_eval.phases.benchmark_specificity import (
    _specificity_metrics,
    run_benchmark_specificity_validation,
)
from brainlike_eval.phases.causal import (
    LayerUnitAdditiveSteering,
    mean_values_by_layer_unit,
    random_layer_units_like,
    rank_layer_units,
    run_ablation_sweep,
    steering_values_by_layer_unit,
)
from brainlike_eval.phases.organization import run_organization_analysis


def test_framework_validation_aliases_are_canonical():
    assert _framework_validation_names(None) == [
        "benchmark-specificity",
    ]
    assert _framework_validation_names("all") == [
        "benchmark-specificity",
    ]
    assert _framework_validation_names("dissociation") == [
        "benchmark-specificity",
    ]
    with pytest.raises(ValueError, match="standalone benchmark-steering"):
        _framework_validation_names("specificity,steering")


def test_framework_default_steps_include_post_validation_organization():
    from brainlike_eval.cli import _framework_steps

    assert _framework_steps(None) == ["hidden-states", "validation"]
    assert _framework_steps("all") == ["hidden-states", "validation", "organization"]
    assert _framework_steps("extract,analysis") == ["hidden-states", "organization"]


def test_hidden_state_cache_complete_requires_localizers_and_analysis(tmp_path):
    domains = ["language", "reasoning"]
    for domain in domains:
        (tmp_path / f"{domain}_target_hidden_states.npy").write_bytes(b"")
        (tmp_path / f"{domain}_control_hidden_states.npy").write_bytes(b"")
        (tmp_path / f"{domain}_hidden_states.npy").write_bytes(b"")
    assert _hidden_state_cache_complete(tmp_path, domains)
    (tmp_path / "reasoning_hidden_states.npy").unlink()
    assert not _hidden_state_cache_complete(tmp_path, domains)


def test_organization_analysis_runs_post_causal_metrics(tmp_path):
    localizer_hs = {
        "language_target": np.array(
            [
                [[5.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                [[6.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            ],
            dtype=np.float32,
        ),
        "language_control": np.zeros((2, 2, 3), dtype=np.float32),
        "reasoning_target": np.array(
            [
                [[0.0, 0.0, 0.0], [0.0, 7.0, 0.0]],
                [[0.0, 0.0, 0.0], [0.0, 8.0, 0.0]],
            ],
            dtype=np.float32,
        ),
        "reasoning_control": np.zeros((2, 2, 3), dtype=np.float32),
    }
    analysis_hs = {
        "language": np.random.RandomState(0).normal(size=(6, 2, 3)).astype(np.float32),
        "reasoning": np.random.RandomState(1).normal(size=(6, 2, 3)).astype(np.float32),
    }
    result = run_organization_analysis(
        localizer_hs,
        analysis_hs,
        tmp_path / "organization",
        domains=["language", "reasoning"],
        localizer_methods=["layer_unit_abs_t"],
        selected_k={"language": 1, "reasoning": 1},
    )

    assert result["analysis"] == "organization"
    assert result["substrates"]["language"]["n_units"] == 1
    assert result["geometry"]["substrate_union_domain_rsa"]["status"] == "ok"
    assert (tmp_path / "organization" / "organization_analysis.json").exists()


def test_selected_k_map_parses_domain_specific_substrate_sizes():
    selected = _selected_k_map("language=50,reasoning=10", domains=["language", "reasoning"])
    assert selected == {"language": 50, "reasoning": 10}


def test_gemma4_uses_image_text_to_text_loader():
    assert infer_model_loader("google/gemma-4-E2B") == "image_text_to_text"
    assert infer_model_loader("google/gemma-4-E2B-it") == "image_text_to_text"
    assert infer_model_loader("google/gemma-3-4b-it") == "causal_lm"


def test_text_processor_adapter_delegates_to_processor_tokenizer():
    class DummyTokenizer:
        pad_token = None
        eos_token = "<eos>"
        pad_token_id = None
        eos_token_id = 2

        def __call__(self, text, **kwargs):
            return {"input_ids": [1, len(text)], "kwargs": kwargs}

        def decode(self, ids, **kwargs):
            return "decoded"

    class DummyProcessor:
        tokenizer = DummyTokenizer()

        def __call__(self, *, text, **kwargs):
            return self.tokenizer(text, **kwargs)

        def decode(self, ids, **kwargs):
            return self.tokenizer.decode(ids, **kwargs)

    adapter = TextProcessorAdapter(DummyProcessor())
    adapter.pad_token = adapter.eos_token
    assert adapter.pad_token == "<eos>"
    assert adapter("abc", add_special_tokens=True)["input_ids"] == [1, 3]
    assert adapter(text=["a", "bc"], padding=True)["input_ids"] == [1, 2]
    assert adapter.decode([1, 2]) == "decoded"


def test_gemma4_loader_uses_processor_and_image_text_auto_class(monkeypatch):
    import transformers

    calls = {}

    class DummyTokenizer:
        pad_token = None
        eos_token = "<eos>"
        pad_token_id = None
        eos_token_id = 2

    class DummyProcessor:
        tokenizer = DummyTokenizer()

    class DummyAutoProcessor:
        @staticmethod
        def from_pretrained(name):
            calls["processor"] = name
            return DummyProcessor()

    class DummyModel:
        def eval(self):
            calls["eval"] = True

    class DummyImageTextModel:
        @staticmethod
        def from_pretrained(name, **kwargs):
            calls["model"] = name
            calls["kwargs"] = kwargs
            return DummyModel()

    monkeypatch.setitem(transformers.__dict__, "AutoProcessor", DummyAutoProcessor)
    monkeypatch.setitem(transformers.__dict__, "AutoModelForImageTextToText", DummyImageTextModel)

    _model, tokenizer = load_model_and_tokenizer(
        "google/gemma-4-E2B",
        dtype="bfloat16",
        output_hidden_states=False,
        loader="image_text_to_text",
        attn_implementation="sdpa",
    )

    assert calls["processor"] == "google/gemma-4-E2B"
    assert calls["model"] == "google/gemma-4-E2B"
    assert calls["kwargs"]["attn_implementation"] == "sdpa"
    assert calls["kwargs"]["output_hidden_states"] is False
    assert calls["eval"] is True
    assert isinstance(tokenizer, TextProcessorAdapter)
    assert tokenizer.pad_token == "<eos>"


def test_rank_layer_units_uses_all_layers_and_dims():
    localizer_hs = {
        "language_target": np.array(
            [
                [[0.0, 1.0, 0.0], [0.0, 20.0, 0.0]],
                [[0.0, 2.0, 0.0], [0.0, 21.0, 0.0]],
            ],
            dtype=np.float32,
        ),
        "language_control": np.zeros((2, 2, 3), dtype=np.float32),
    }
    units, scores = rank_layer_units(localizer_hs, "language", method="layer_unit_signed_t")
    assert scores.shape == (2, 3)
    assert tuple(units[0]) == (1, 1)


def test_layer_unit_means_and_random_preserve_layer_counts():
    analysis_hs = {"language": np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)}
    units = [(0, 1), (2, 3), (2, 1)]
    means = mean_values_by_layer_unit(analysis_hs, units)
    assert set(means) == {0, 2}
    assert means[2]["dims"].tolist() == [3, 1]
    random_units = random_layer_units_like(units, width=4, rng=np.random.RandomState(0), exclude_units=units)
    assert [layer for layer, _dim in random_units].count(0) == 1
    assert [layer for layer, _dim in random_units].count(2) == 2


def test_layer_unit_steering_values_use_target_minus_control():
    localizer_hs = {
        "language_target": np.array(
            [
                [[1.0, 5.0, 0.0], [0.0, 2.0, 9.0]],
                [[3.0, 7.0, 0.0], [0.0, 4.0, 11.0]],
            ],
            dtype=np.float32,
        ),
        "language_control": np.array(
            [
                [[0.0, 1.0, 0.0], [0.0, 1.0, 3.0]],
                [[0.0, 3.0, 0.0], [0.0, 1.0, 5.0]],
            ],
            dtype=np.float32,
        ),
    }
    values = steering_values_by_layer_unit(localizer_hs, "language", [(0, 1), (1, 2)])
    assert values[0]["values"].tolist() == pytest.approx([4.0])
    assert values[1]["values"].tolist() == pytest.approx([6.0])


def test_layer_unit_additive_steering_hook_adds_selected_values():
    class IdentityLayer(torch.nn.Module):
        def forward(self, hidden):
            return hidden

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([IdentityLayer(), IdentityLayer()])

    model = DummyModel()
    hidden = torch.zeros(1, 2, 4)
    values = {1: {"dims": np.asarray([2]), "values": np.asarray([3.0], dtype=np.float32)}}
    with LayerUnitAdditiveSteering(model, [(1, 2)], values, alpha=2.0):
        edited = model.model.layers[1](hidden)
    assert edited[0, 0, 2].item() == pytest.approx(6.0)
    assert edited[0, 0, 1].item() == 0.0


def test_ablation_sweep_rejects_single_layer_methods():
    with pytest.raises(ValueError, match="all-layer layer-unit"):
        run_ablation_sweep(
            model=None,
            tokenizer=None,
            localizer_hs={},
            analysis_hs={"language": np.zeros((1, 2, 3), dtype=np.float32)},
            eval_texts={"language": ["x"]},
            k_values=[1],
            localizer_method="t_test",
        )


def test_specificity_metrics_are_self_vs_offtarget_not_random():
    drops = {
        "language": 0.5,
        "reasoning": 0.1,
        "emotion": -0.1,
        "tom": 0.2,
    }
    row = _specificity_metrics(drops, "language", ["language", "reasoning", "emotion", "tom"])
    assert row["target_drop"] == pytest.approx(0.5)
    assert row["off_target_mean_drop"] == pytest.approx((0.1 - 0.1 + 0.2) / 3)
    assert row["specificity_ic"] == pytest.approx(0.5 - ((0.1 - 0.1 + 0.2) / 3))
    assert row["max_specific"] is True


def test_benchmark_specificity_rejects_single_layer_methods_before_model_use():
    with pytest.raises(ValueError, match="all-layer layer-unit"):
        run_benchmark_specificity_validation(
            model=None,
            tokenizer=None,
            config={},
            localizer_hs={},
            analysis_hs={"language": np.zeros((1, 2, 3), dtype=np.float32)},
            output_dir="/tmp/unused",
            localizer_methods=["t_test"],
        )


def test_benchmark_steering_reports_signed_and_magnitude_specificity():
    score_deltas = {
        "language": -0.5,
        "reasoning": -0.1,
        "emotion": 0.2,
        "tom": 0.0,
    }
    drops = {domain: -delta for domain, delta in score_deltas.items()}
    row = _steering_specificity_metrics(score_deltas, drops, "language", ["language", "reasoning", "emotion", "tom"])
    assert row["target_score_delta"] == pytest.approx(-0.5)
    assert row["target_abs_delta"] == pytest.approx(0.5)
    assert row["off_target_mean_abs_delta"] == pytest.approx((0.1 + 0.2 + 0.0) / 3)
    assert row["abs_specific"] is True


def test_benchmark_steering_rejects_single_layer_methods_before_model_use():
    with pytest.raises(ValueError, match="all-layer layer-unit"):
        run_benchmark_steering_validation(
            model=None,
            tokenizer=None,
            config={},
            localizer_hs={},
            analysis_hs={"language": np.zeros((1, 2, 3), dtype=np.float32)},
            output_dir="/tmp/unused",
            localizer_methods=["t_test"],
        )
