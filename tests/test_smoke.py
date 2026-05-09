import numpy as np
import pytest
import torch

from brainlike_eval.config import run_tag
from brainlike_eval.data.loaders import (
    _choice_label,
    _exploretom_mc_sample_from_item,
    _exploretom_false_belief_row,
    _tom_answer_family,
    arc_sample_from_item,
    load_benchmark_sets,
    load_bigtom_analysis,
    load_emotion_analysis,
    load_envent_appraisal_localizer,
    load_reasoning_benchmark,
    prontoqa_sample_from_item,
)
from brainlike_eval.data.schemas import Sample
from brainlike_eval.evaluation import accepted_answers, choice_candidates, choice_log_likelihoods, evaluate_forced_choice_samples
from brainlike_eval.phases.causal import mean_values_by_layer_unit, random_layer_units_like, rank_dims, rank_layer_units
from brainlike_eval.phases.benchmark import _benchmark_row_payload, _overlap_audit
from brainlike_eval.phases.contrastive import _split_localizer_indices
from brainlike_eval.phases.geometry import linear_cka
from brainlike_eval.phases.localization import iou, run_localization, topk_mask
from brainlike_eval.phases.directions import dim_select, mean_diff_direction
from brainlike_eval.phases.dissociation import extract_cross_task_matrix
from brainlike_eval.phases.robustness import iou_chance_baseline
from brainlike_eval.phases.rsa import run_domain_rsa
from brainlike_eval.plotting.paper import _pair_matrix, generate_aggregate_figures, generate_standard_figures
from brainlike_eval.models.hidden_states import (
    TextProcessorAdapter,
    infer_model_loader,
    load_model_and_tokenizer,
)
from brainlike_eval.summary import format_summary, summarize_run


def test_topk_mask_selects_expected_fraction():
    t = np.arange(100)
    mask = topk_mask(t, 10.0)
    assert mask.sum() == 10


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
    monkeypatch.setitem(
        transformers.__dict__,
        "AutoModelForImageTextToText",
        DummyImageTextModel,
    )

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


def test_signed_t_test_is_separate_from_abs_t_test():
    # Dim 0 is strongly negative, dim 1 is strongly positive. The legacy
    # two-sided localizer should select both at 50%, while signed_t_test should
    # prefer the positive contrast first.
    localizer_hs = {
        "language_target": np.array([[[0.0, 10.0, 0.0]], [[0.0, 11.0, 0.0]]], dtype=np.float32),
        "language_control": np.array([[[10.0, 0.0, 0.0]], [[11.0, 0.0, 0.0]]], dtype=np.float32),
    }
    loc = run_localization(localizer_hs, layer=0, top_k_percent=50.0)
    assert "signed_t_test_neuron_sets" in loc
    assert 0 in loc["neuron_sets"]["language"]
    assert 1 in loc["signed_t_test_neuron_sets"]["language"]
    assert 0 not in loc["signed_t_test_neuron_sets"]["language"]


def test_rank_dims_supports_signed_t_test():
    localizer_hs = {
        "language_target": np.array([[[0.0, 10.0, 2.0]], [[0.0, 11.0, 3.0]]], dtype=np.float32),
        "language_control": np.array([[[10.0, 0.0, 2.0]], [[11.0, 0.0, 3.0]]], dtype=np.float32),
    }
    abs_order, _ = rank_dims(localizer_hs, "language", layer=0, method="t_test")
    signed_order, _ = rank_dims(localizer_hs, "language", layer=0, method="signed_t_test")
    assert abs_order[0] in {0, 1}
    assert signed_order[0] == 1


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


def test_contrastive_split_keeps_selection_and_eval_disjoint():
    split = _split_localizer_indices(10, 12, heldout_fraction=0.5, max_eval_samples=3, seed=0)
    assert len(split["target_eval_idx"]) == 3
    assert len(split["control_eval_idx"]) == 3
    assert set(split["target_eval_idx"]).isdisjoint(set(split["target_select_idx"]))
    assert set(split["control_eval_idx"]).isdisjoint(set(split["control_select_idx"]))


def test_iou():
    a = np.array([True, True, False])
    b = np.array([False, True, True])
    assert iou(a, b) == 1 / 3


def test_linear_cka_identity_is_high():
    rng = np.random.RandomState(0)
    x = rng.randn(20, 8)
    assert linear_cka(x, x) > 0.99


def test_pair_matrix_accepts_clean_keys():
    matrix = _pair_matrix({"language_vs_reasoning": 0.25, "tom_vs_emotion": 0.5})
    assert matrix[0, 1] == 0.25
    assert matrix[2, 3] == 0.5


def test_generate_standard_figures_smoke(tmp_path):
    results = tmp_path / "results"
    figures = tmp_path / "figures"
    results.mkdir()
    (results / "phase1_localization.json").write_text(
        """{
          "per_layer": {
            "language": {"layers": [{"mean_abs_t": 1.0}, {"mean_abs_t": 2.0}]},
            "reasoning": {"layers": [{"mean_abs_t": 0.5}, {"mean_abs_t": 1.5}]},
            "emotion": {"layers": [{"mean_abs_t": 0.2}, {"mean_abs_t": 0.4}]},
            "tom": {"layers": [{"mean_abs_t": 0.3}, {"mean_abs_t": 0.7}]}
          }
        }""",
        encoding="utf-8",
    )
    (results / "phase2_geometry.json").write_text(
        """{
          "pairwise_cka": {
            "language_vs_reasoning": 0.2,
            "language_vs_emotion": 0.1,
            "language_vs_tom": 0.3,
            "reasoning_vs_emotion": 0.15,
            "reasoning_vs_tom": 0.25,
            "emotion_vs_tom": 0.12
          },
          "layerwise_cka": {
            "language_vs_reasoning": [0.1, 0.2],
            "language_vs_emotion": [0.1, 0.1],
            "language_vs_tom": [0.2, 0.3],
            "reasoning_vs_emotion": [0.1, 0.15],
            "reasoning_vs_tom": [0.2, 0.25],
            "emotion_vs_tom": [0.1, 0.12]
          }
        }""",
        encoding="utf-8",
    )
    np.save(results / "connectivity_matrix.npy", np.eye(4, dtype=np.float32))
    (results / "phase3_connectivity.json").write_text(
        """{"neuron_labels": [["language", 0], ["reasoning", 1], ["emotion", 2], ["tom", 3]]}""",
        encoding="utf-8",
    )
    (results / "phase3_topology.json").write_text(
        """{"brain_likeness": {"component_scores": {"specialization": 0.5, "small_world": 0.4}, "composite_score": 0.45}}""",
        encoding="utf-8",
    )

    written = generate_standard_figures(results, figures, formats=("png",))
    stems = {path.stem for path in written}
    assert "fig1_per_layer_selectivity" in stems
    assert "fig2_cka_heatmap" in stems
    assert "fig4_cka_layer_evolution" in stems
    assert "fig_connectivity_matrix" in stems
    assert "fig_topology_summary" in stems


def test_generate_aggregate_figures_smoke(tmp_path):
    root = tmp_path / "results"
    figures = tmp_path / "figures"
    for name, cka, rsa, pass_value in [
        ("Qwen2.5-1.5B_n500_prontoqa_bigtom", 0.08, 0.72, 0.05),
        ("Qwen2.5-3B-Instruct_n500_prontoqa_bigtom", 0.04, 0.74, 0.20),
    ]:
        results = root / name
        causal = results / "causal_validation"
        dim = results / "causal_validation_dim"
        causal.mkdir(parents=True)
        dim.mkdir(parents=True)
        (results / "phase2_geometry.json").write_text(
            f"""{{
              "pairwise_cka": {{
                "language_vs_reasoning": {cka},
                "language_vs_emotion": 0.03,
                "language_vs_tom": 0.07,
                "reasoning_vs_emotion": 0.02,
                "reasoning_vs_tom": 0.01,
                "emotion_vs_tom": 0.04
              }}
            }}""",
            encoding="utf-8",
        )
        (results / "phase3_rsa.json").write_text(
            f"""{{
              "target_layer": {{
                "layer": 3,
                "rsa_spearman": {rsa},
                "p_value_greater": 0.005,
                "between_minus_within": 0.5
              }}
            }}""",
            encoding="utf-8",
        )
        (results / "phase1_localization.json").write_text(
            """{
              "t_values": {
                "language": [5, 4, 3, 2, 1, 0],
                "reasoning": [0, 1, 2, 3, 4, 5],
                "emotion": [3, 0, 5, 0, 4, 0],
                "tom": [0, 4, 0, 5, 0, 3]
              },
              "dim_values": {
                "language": [6, 0, 5, 0, 4, 0],
                "reasoning": [0, 6, 0, 5, 0, 4],
                "emotion": [4, 5, 0, 6, 0, 0],
                "tom": [0, 0, 4, 0, 5, 6]
              }
            }""",
            encoding="utf-8",
        )
        cross = f"""{{
          "available_k": [1, 10],
          "matrices": {{
            "1": {{
              "IC": {{"language": {pass_value}, "reasoning": -0.1}},
              "IC_pvalue_permutation": {{"language": 0.0002, "reasoning": 1.0}}
            }},
            "10": {{
              "IC": {{"emotion": 0.2, "tom": 0.0}},
              "IC_pvalue_permutation": {{"emotion": 0.0002, "tom": 0.5}}
            }}
          }}
        }}"""
        exp1 = "{" + ",".join(
            f"""
            "{domain}": {{
              "baseline": {{"{domain}": {{"loss": 1.0}}}},
              "sweep": {{
                "1": {{
                  "domain_specific": {{"{domain}": {{"loss": {1.0 + pass_value}}}}},
                  "random_runs": [{{"{domain}": {{"loss": 1.0}}}}]
                }},
                "10": {{
                  "domain_specific": {{"{domain}": {{"loss": {1.0 + pass_value / 2.0}}}}},
                  "random_runs": [{{"{domain}": {{"loss": 1.0}}}}]
                }}
              }}
            }}
            """
            for domain in ["language", "reasoning", "emotion", "tom"]
        ) + "}"
        (causal / "cross_task_matrix.json").write_text(cross, encoding="utf-8")
        (dim / "cross_task_matrix.json").write_text(cross, encoding="utf-8")
        (causal / "exp1_sweep.json").write_text(exp1, encoding="utf-8")
        (dim / "exp1_sweep.json").write_text(exp1, encoding="utf-8")

    written = generate_aggregate_figures(root, figures, model_prefix="Qwen2.5", formats=("png",))
    stems = {path.stem for path in written}
    assert "aggregate_metrics" in stems
    assert "aggregate_cka_scaling" in stems
    assert "aggregate_validated_iou" in stems
    assert "aggregate_adaptive_target_effect" in stems
    assert "aggregate_adaptive_specialization" in stems
    assert "aggregate_localizer_comparison" in stems
    assert "aggregate_adaptive_k_map" in stems


def test_dim_direction_and_select():
    target = np.zeros((8, 6))
    control = np.zeros((8, 6))
    target[:, 2] = 3.0
    control[:, 4] = 4.0
    selected = dim_select(target, control, k_count=2)
    assert set(selected.tolist()) == {2, 4}
    direction = mean_diff_direction(target, control, normalize=False)
    assert direction[2] == 3.0
    assert direction[4] == -4.0


def test_cross_task_matrix_sigma_ic_smoke():
    domains = ["language", "reasoning", "emotion", "tom"]
    exp1 = {}
    for ablate in domains:
        baseline = {domain: {"loss": 1.0} for domain in domains}
        specific = {
            domain: {"loss": 1.5 if domain == ablate else 1.1}
            for domain in domains
        }
        random_runs = [
            {domain: {"loss": 1.05} for domain in domains},
            {domain: {"loss": 1.06} for domain in domains},
        ]
        exp1[ablate] = {
            "baseline": baseline,
            "sweep": {
                "10": {
                    "domain_specific": specific,
                    "anti_selective": {domain: {"loss": 1.02} for domain in domains},
                    "random_runs": random_runs,
                }
            },
        }
    matrix = extract_cross_task_matrix(exp1, 10, n_permutations=10, n_bootstrap=10)
    assert matrix["IC"]["language"] > 0
    assert matrix["IC_pvalue_permutation"]["language"] > 0
    assert matrix["sigma_matrix"]["language"]["language"] is not None


def test_iou_chance_baseline():
    chance = iou_chance_baseline(1000, 1.0)
    assert chance["k"] == 10
    assert chance["expected_iou"] > 0


def test_run_tag_includes_analysis_suffix():
    config = {
        "model": {"name": "meta-llama/Llama-3.2-1B", "pooling": "last_token"},
        "data": {"samples_per_category": 500, "debug_samples": 50},
        "paths": {"tag_suffix": "prontoqa_bigtom"},
    }
    assert run_tag(config) == "Llama-3.2-1B_n500_prontoqa_bigtom"


def test_prontoqa_sample_formatter():
    sample = prontoqa_sample_from_item(
        {
            "id": "example1",
            "context": "Every cat is a mammal. Max is a cat.",
            "question": "Is Max a mammal?",
            "options": ["A) True", "B) False"],
            "answer": "A",
        },
        "Facts: {context}\nQuestion: {question}\nA) {A} B) {B}\nAnswer:",
    )
    assert sample is not None
    assert sample.category == "reasoning"
    assert sample.meta["source"] == "prontoqa"
    assert "Every cat is a mammal" in sample.text
    assert "A) True" in sample.text


def test_arc_sample_formatter_preserves_answer_after_relabeling():
    sample = arc_sample_from_item(
        {
            "id": "arc-1",
            "question": "What changes water into ice?",
            "choices": {"label": ["1", "2", "3"], "text": ["heating", "freezing", "mixing"]},
            "answerKey": "2",
        },
        "Question: {question}\n{options}\nAnswer:",
    )
    assert sample is not None
    assert sample.meta["options"] == {"A": "heating", "B": "freezing", "C": "mixing"}
    assert sample.meta["answer"] == "B"
    assert sample.meta["score_labels"] is True
    assert "B) freezing" in sample.text


def test_choice_label_supports_more_than_26_options():
    assert _choice_label(0) == "A"
    assert _choice_label(25) == "Z"
    assert _choice_label(26) == "AA"


def test_bigtom_analysis_loader_uses_local_conditions(tmp_path):
    cond = tmp_path / "conditions" / "0_forward_belief_false_belief"
    cond.mkdir(parents=True)
    (cond / "stories.csv").write_text(
        "Ava put the book in the box.;Where does Ava think the book is?;in the box;on the shelf\n",
        encoding="utf-8",
    )
    config = {
        "data": {"tom": {"bigtom_dir": str(tmp_path / "conditions")}},
        "prompts": {"tom_tomi": "{story}\nQuestion: {question}\nYour answer is:"},
    }
    samples = load_bigtom_analysis(config, n=10, seed=0)
    assert len(samples) == 1
    assert samples[0].meta["source"] == "bigtom_analysis"
    assert samples[0].meta["condition"] == "0_forward_belief_false_belief"
    assert samples[0].meta["answer"] == "in the box"
    assert samples[0].meta["options"] == {"A": "in the box", "B": "on the shelf"}
    assert "Ava put the book" in samples[0].text


def test_choice_log_likelihood_scores_answer_suffixes():
    class DummyTokenizer:
        pad_token_id = 0
        eos_token_id = 0

        def __call__(self, text, add_special_tokens=True):
            ids = [1] if add_special_tokens else []
            ids.extend((ord(char) % 50) + 2 for char in text)
            return {"input_ids": ids}

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()))

        def forward(self, input_ids=None, attention_mask=None):
            del attention_mask
            batch, length = input_ids.shape
            logits = torch.zeros(batch, length, 64, device=input_ids.device)
            logits[..., (ord("A") % 50) + 2] = 3.0
            return type("Output", (), {"logits": logits})

    scores = choice_log_likelihoods(
        DummyModel(),
        DummyTokenizer(),
        [("Question: pick one.\nAnswer:", ["A", "B"])],
        max_length=64,
    )
    assert scores[0][0]["choice"] == "A"
    assert scores[0][0]["score"] > scores[0][1]["score"]
    assert scores[0][0]["token_count"] == scores[0][1]["token_count"]


def test_forced_choice_samples_report_accuracy_and_margin():
    class DummyTokenizer:
        pad_token_id = 0
        eos_token_id = 0

        def __call__(self, text, add_special_tokens=True):
            ids = [1] if add_special_tokens else []
            ids.extend((ord(char) % 50) + 2 for char in text)
            return {"input_ids": ids}

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()))

        def forward(self, input_ids=None, attention_mask=None):
            del attention_mask
            batch, length = input_ids.shape
            logits = torch.zeros(batch, length, 64, device=input_ids.device)
            logits[..., (ord("A") % 50) + 2] = 3.0
            return type("Output", (), {"logits": logits})

    samples = [
        Sample(
            text="Question: pick one.\nAnswer:",
            category="reasoning",
            meta={"answer": "A", "options": {"A": "true", "B": "false"}},
        )
    ]
    result = evaluate_forced_choice_samples(
        DummyModel(),
        DummyTokenizer(),
        "reasoning",
        samples,
        max_length=64,
        keep_examples=1,
    )
    assert result["accuracy"] == 1.0
    assert result["mean_margin"] > 0
    assert result["examples"][0]["correct"] is True


def test_benchmark_loader_only_loads_requested_domains(monkeypatch):
    import brainlike_eval.data.loaders as loaders

    called = []

    def boom_language(*args, **kwargs):
        raise AssertionError("language benchmark should not load when language is not requested")

    def fake_reasoning(*args, **kwargs):
        called.append("reasoning")
        return [Sample(text="Reasoning", category="reasoning", meta={"answer": "A", "options": {"A": "yes", "B": "no"}})]

    monkeypatch.setattr(loaders, "load_language_benchmark", boom_language)
    monkeypatch.setattr(loaders, "load_reasoning_benchmark", fake_reasoning)
    config = {
        "data": {"samples_per_category": 1, "debug_samples": 1, "seed": 0},
        "prompts": {"emotion": ""},
    }
    out = load_benchmark_sets(config, domains=["reasoning"])
    assert list(out) == ["reasoning"]
    assert called == ["reasoning"]


def test_tom_benchmark_uses_separate_configured_dataset(monkeypatch):
    import brainlike_eval.data.loaders as loaders

    called = []

    def fake_exploretom(config, n, seed):
        called.append((config["data"]["tom"]["benchmark_dataset"], n, seed))
        return [
            Sample(
                text="Story\nQuestion: What does Ada believe?\nYour answer is:",
                category="tom",
                meta={"source": "exploretom_mc", "answer": "A", "options": {"A": "yes", "B": "no"}},
            )
        ]

    monkeypatch.setattr(loaders, "load_exploretom_mc_benchmark", fake_exploretom)
    config = {
        "data": {
            "samples_per_category": 1,
            "debug_samples": 1,
            "seed": 7,
            "tom": {"analysis_dataset": "bigtom", "benchmark_dataset": "exploretom_mc"},
        },
        "prompts": {"emotion": "", "tom_tomi": "{story}\nQuestion: {question}\nYour answer is:"},
    }
    out = load_benchmark_sets(config, domains=["tom"])
    assert out["tom"][0].meta["source"] == "exploretom_mc"
    assert called == [("exploretom_mc", 1, 7)]


def test_reasoning_benchmark_can_mix_prontoqa_and_arc(monkeypatch):
    import brainlike_eval.data.loaders as loaders

    calls = []

    def fake_prontoqa(config, n, seed):
        calls.append(("prontoqa", n, seed))
        return [
            Sample(
                text=f"ProntoQA {idx}",
                category="reasoning",
                meta={"source": "prontoqa", "answer": "A", "options": {"A": "yes", "B": "no"}},
            )
            for idx in range(n)
        ]

    def fake_arc(config, n, seed):
        calls.append(("arc", n, seed))
        return [
            Sample(
                text=f"ARC {idx}",
                category="reasoning",
                meta={"source": "arc_challenge", "answer": "A", "options": {"A": "yes", "B": "no"}},
            )
            for idx in range(n)
        ]

    monkeypatch.setattr(loaders, "load_prontoqa_analysis", fake_prontoqa)
    monkeypatch.setattr(loaders, "load_arc_analysis", fake_arc)
    config = {"data": {"reasoning": {"benchmark_dataset": "prontoqa_arc"}}}

    samples = load_reasoning_benchmark(config, n=5, seed=11)
    assert len(samples) == 5
    assert {sample.meta["source"] for sample in samples} == {"prontoqa", "arc_challenge"}
    assert calls == [("prontoqa", 2, 11), ("arc", 3, 12)]


def test_exploretom_mc_sample_uses_labeled_options():
    config = {
        "data": {"tom": {"exploretom_max_choices": 2}},
        "prompts": {"tom_mc": "{story}\nQuestion: {question}\n{options}\nYour answer is:"},
    }
    item = {
        "doc_id": 12,
        "infilled_story": "Ada left the room. Ben moved the apple.",
        "cleaned_question": "Where does Ada think the apple is?",
        "expected_answers": ["Ada thinks the apple is in the basket.", "basket", "Final Answer:\nbasket"],
        "wrong_answers": ["Ada thinks the apple is in the box.", "box", "I don't know."],
        "qprop=nth_order": 1,
    }
    sample = _exploretom_mc_sample_from_item(
        config,
        item,
        source_config="facebook_level_1",
        row_idx=0,
        rng=np.random.RandomState(0),
    )
    assert sample is not None
    assert sample.meta["source"] == "exploretom_mc"
    assert sample.meta["id"] == "facebook_level_1:12"
    assert set(sample.meta["options"].values()) == {"basket", "box"}
    assert sample.meta["options"][sample.meta["answer"]] == "basket"
    assert "A)" in sample.text and "B)" in sample.text
    assert sample.meta["score_labels"] is True
    candidates = choice_candidates("tom", sample)
    assert {row["score_text"] for row in candidates} == set(sample.meta["options"])


def test_tom_answer_family_groups_knowledge_answers():
    assert _tom_answer_family("yes") == "yes"
    assert _tom_answer_family("does not know about it") == "negative_knowledge"
    assert _tom_answer_family("knows about it") == "positive_knowledge"
    assert _tom_answer_family("the basket") == "other"


def test_language_blimp_candidates_score_sentence_text():
    sample = Sample(
        text="",
        category="language",
        meta={
            "source": "blimp",
            "answer": "A",
            "options": {"A": "The cat sleeps.", "B": "The cat sleep."},
        },
    )
    candidates = choice_candidates("language", sample)
    assert candidates[0]["label"] == "A"
    assert candidates[0]["text"] == "The cat sleeps."
    assert candidates[0]["score_text"] == "The cat sleeps."
    assert candidates[0]["correct"] is True
    assert candidates[1]["score_text"] == "The cat sleep."
    assert accepted_answers("language", sample) == ["A", "The cat sleeps."]


def test_exploretom_false_belief_filter_accepts_expected_flags():
    assert _exploretom_false_belief_row({"sprop=is_false_belief_story_1st": True})
    assert _exploretom_false_belief_row({"sprop=is_false_belief_story_1st": "true"})
    assert not _exploretom_false_belief_row({"sprop=is_false_belief_story_1st": False})
    assert not _exploretom_false_belief_row({"qprop=nth_order": 1})


def test_domain_rsa_detects_domain_structure():
    rng = np.random.RandomState(0)
    hidden = {}
    for idx, domain in enumerate(["language", "reasoning", "emotion", "tom"]):
        base = np.zeros(6)
        base[idx] = 5.0
        hidden[domain] = (base + 0.05 * rng.randn(10, 3, 6)).astype(np.float32)
    result = run_domain_rsa(
        hidden,
        layer=-1,
        n_per_domain=8,
        n_permutations=5,
        layerwise=True,
        seed=0,
    )
    target = result["target_layer"]
    assert target["rsa_spearman"] > 0.5
    assert target["between_minus_within"] > 0
    assert len(result["layerwise"]) == 3


def test_envent_loader_uses_released_csv_schema(tmp_path):
    stim_dir = tmp_path / "emotion_appraisal"
    stim_dir.mkdir()
    header = (
        "round_number,emotion,text_id,hidden_emo_text,predict_event,pleasantness,"
        "other_responsblt,chance_control\n"
    )
    train_rows = [
        "round-2,joy,1,I got the job I wanted.,5,5,1,1\n",
        "round-2,sadness,2,My friend moved away.,3,1,1,2\n",
        "round-2,anger,3,Someone scratched my car.,4,1,5,1\n",
        "round-2,guilt,4,I forgot my sister's birthday.,4,1,1,1\n",
    ]
    val_header = "round_number,emotion,text_id,predict_event,pleasantness,other_responsblt,chance_control\n"
    val_rows = ["pretest,guilt,4,4,1,1,1\n"]
    (stim_dir / "enVent_gen_Data.csv").write_text(header + "".join(train_rows), encoding="utf-8")
    (stim_dir / "enVent_val_Data.csv").write_text(val_header + "".join(val_rows), encoding="utf-8")
    (stim_dir / "enVent_val_NoText.csv").write_text(
        "round_number,emotion,text_id,pleasantness\nround-2,guilt,999,1\n",
        encoding="utf-8",
    )
    config = {
        "data": {
            "emotion": {
                "localizer": "envent_appraisal",
                "envent_dir": str(stim_dir),
                "envent_localizer_files": ["enVent_gen_Data.csv"],
                "envent_analysis_files": ["enVent_val_Data.csv"],
                "envent_prompt_index": 0,
                "envent_shots": ["joy", "sadness"],
            }
        }
    }

    target, control = load_envent_appraisal_localizer(config, "{text}", n=3, seed=0)
    assert len(target) == len(control) == 3
    assert "What are the inferred emotions" in target[0].text
    assert "What is the first word" in control[0].text
    assert target[0].meta["raw_text"] == control[0].meta["raw_text"]
    assert target[0].meta["source"] == "envent_appraisal"
    assert "pleasantness" in target[0].meta["appraisals"]

    analysis = load_emotion_analysis(config, "{text}", n=1, seed=0)
    assert analysis[0].meta["source_file"] == "enVent_val_Data.csv"
    assert analysis[0].meta["label_source_file"] == "enVent_val_Data.csv"
    assert analysis[0].meta["text_source_file"] == "enVent_gen_Data.csv"
    assert analysis[0].meta["raw_text"] == "I forgot my sister's birthday."
    assert analysis[0].meta["condition"] == "emotion_analysis"

    config["data"]["emotion"]["envent_analysis_files"] = ["enVent_val_NoText.csv"]
    with pytest.raises(ValueError, match="No usable enVENT rows"):
        load_emotion_analysis(config, "{text}", n=1, seed=0)


def test_overlap_audit_marks_heldout_envent_file():
    localizer = (
        [
            Sample(
                text="Emotion prompt A",
                category="emotion",
                meta={
                    "source_file": "enVent_gen_Data.csv",
                    "round_number": "round-2",
                    "text_id": "1",
                    "raw_text": "I got the job.",
                },
            )
        ],
        [
            Sample(
                text="Control prompt A",
                category="emotion",
                meta={
                    "source_file": "enVent_gen_Data.csv",
                    "round_number": "round-2",
                    "text_id": "1",
                    "raw_text": "I got the job.",
                },
            )
        ],
    )
    benchmark = [
        Sample(
            text="Emotion prompt B",
            category="emotion",
            meta={
                "source_file": "enVent_val_Data.csv",
                "round_number": "round-2",
                "text_id": "2",
                "raw_text": "I forgot a birthday.",
            },
        )
    ]
    audit = _overlap_audit("emotion", localizer, benchmark)
    assert audit["validation_scope"] == "within_family_heldout_file"
    assert audit["exact_prompt_overlap"] == 0
    assert audit["raw_text_overlap"] == 0
    assert audit["source_file_overlap"] == 0


def test_overlap_audit_warns_on_same_envent_rows():
    localizer = (
        [
            Sample(
                text="Emotion prompt A",
                category="emotion",
                meta={
                    "source_file": "enVent_gen_Data.csv",
                    "round_number": "round-2",
                    "text_id": "1",
                    "raw_text": "I got the job.",
                },
            )
        ],
        [],
    )
    benchmark = [
        Sample(
            text="Emotion prompt A",
            category="emotion",
            meta={
                "source_file": "enVent_gen_Data.csv",
                "round_number": "round-2",
                "text_id": "1",
                "raw_text": "I got the job.",
            },
        )
    ]
    audit = _overlap_audit("emotion", localizer, benchmark)
    assert audit["validation_scope"] == "exact_prompt_overlap_warning"
    assert audit["exact_prompt_overlap"] == 1
    assert audit["raw_text_overlap"] == 1


def test_overlap_audit_marks_external_tom_benchmark():
    localizer = (
        [
            Sample(
                text="BigToM localizer prompt",
                category="tom",
                meta={"source": "bigtom_target", "condition": "false_belief", "question": "Where is it?", "answer": "box"},
            )
        ],
        [],
    )
    benchmark = [
        Sample(
            text="ExploreToM benchmark prompt",
            category="tom",
            meta={
                "source": "exploretom_mc",
                "id": "facebook_level_1:12",
                "question": "What does Ada believe?",
                "answer": "A",
                "options": {"A": "yes", "B": "no"},
            },
        )
    ]
    audit = _overlap_audit("tom", localizer, benchmark)
    assert audit["validation_scope"] == "external_tom_benchmark"
    assert audit["benchmark_sources"] == ["exploretom_mc"]
    assert audit["semantic_key_overlap"] == 0


def test_benchmark_payload_records_random_rank_p_value():
    baseline = {"mean_margin": 1.0, "accuracy": 0.8}
    specific = {"mean_margin": 0.4, "accuracy": 0.6}
    random_runs = [
        {"mean_margin": 0.9, "accuracy": 0.8},
        {"mean_margin": 0.7, "accuracy": 0.7},
        {"mean_margin": 0.2, "accuracy": 0.5},
    ]
    random_drops = [0.1, 0.3, 0.8]
    row = _benchmark_row_payload(baseline, specific, random_runs, random_drops, "mean_margin")
    assert row["specific_drop"] == pytest.approx(0.6)
    assert row["random_n"] == 3
    # One random drop is at least as large as the localized drop, with +1
    # smoothing in numerator and denominator.
    assert row["random_p_value"] == pytest.approx(2 / 4)


def test_summarize_run_smoke(tmp_path):
    results = tmp_path / "results"
    causal = results / "causal_validation"
    causal.mkdir(parents=True)
    (results / "phase1_localization.json").write_text(
        """{"per_layer": {"language": {"layers": [{"mean_abs_t": 1.0}, {"mean_abs_t": 3.0}]}}}""",
        encoding="utf-8",
    )
    (results / "phase2_geometry.json").write_text(
        """{"pairwise_cka": {"language_vs_reasoning": 0.2}, "compactness": {"language": 0.9}}""",
        encoding="utf-8",
    )
    (results / "phase3_rsa.json").write_text(
        """{"target_layer": {"layer": 1, "rsa_spearman": 0.3, "p_value_greater": 0.01, "between_minus_within": 0.2},
            "layerwise": [{"layer": 0, "rsa_spearman": 0.1, "between_minus_within": 0.05},
                          {"layer": 1, "rsa_spearman": 0.3, "between_minus_within": 0.2}]}""",
        encoding="utf-8",
    )
    (causal / "exp1_sweep.json").write_text(
        """{"language": {"baseline": {"language": {"loss": 1.0}},
            "sweep": {"10": {"domain_specific": {"language": {"loss": 1.4}},
                             "random_runs": [{"language": {"loss": 1.1}}]}}}}""",
        encoding="utf-8",
    )
    (causal / "cross_task_matrix.json").write_text(
        """{"available_k": [10], "matrices": {"10": {"IC": {"language": 0.2},
            "IC_pvalue_permutation": {"language": 0.01},
            "IC_ci95": {"language": [0.1, 0.3]}}}}""",
        encoding="utf-8",
    )
    summary = summarize_run(results)
    text = format_summary(summary)
    assert summary["phase1_peaks"]["language"]["peak_layer"] == 1
    assert "Phase 3 RSA Target" in text
    assert "self-random=0.3000" in text
