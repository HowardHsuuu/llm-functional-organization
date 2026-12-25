"""Offline integration tests for two Hugging Face decoder architectures."""

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import AutoModelForCausalLM, LlamaConfig, PreTrainedTokenizerFast, Qwen2Config

from funcorg import PromptPair, localize, localize_pairs
from funcorg._inference import collect


@pytest.mark.parametrize("config_class", [Qwen2Config, LlamaConfig])
def test_decoder_localization_and_loss_match_hugging_face(config_class):
    vocab = {word: i for i, word in enumerate(["[UNK]", "cat", "bird", "one", "two", "three"])}
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    config = config_class(
        vocab_size=len(tokenizer),
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        hidden_size=16,
        intermediate_size=32,
        max_position_embeddings=32,
        bos_token_id=None,
        eos_token_id=None,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model = AutoModelForCausalLM.from_config(config).eval()
    study = localize(
        model,
        tokenizer,
        {"animals": ["cat", "bird cat"], "numbers": ["one", "two three one"]},
        top_k=3,
    )
    prompts = ["one two three", "bird one", "two three"]
    effects = study.evaluate({"mixed": prompts}, n_random=1, seed=42)
    assert len(effects) == 2
    assert len(study.overlap()) == 1
    nll, count = 0.0, 0
    with torch.no_grad():
        for text in prompts:
            ids = tokenizer(text, return_tensors="pt")["input_ids"]
            n = ids.shape[1] - 1
            nll += model(input_ids=ids, labels=ids, use_cache=False).loss.item() * n
            count += n
    for row in effects:
        assert row["baseline"] == pytest.approx(-nll / count, abs=1e-5)
        assert row["n_predictions"] == count
        assert len(row["random_drops"]) == 1
        assert abs(row["drop"]) > 1e-7
    assert all(not layer._forward_hooks for layer in model.model.layers)

    model.zero_grad(set_to_none=True)
    training = {"numbers": [PromptPair("one two", "three", " three", " one two")]}
    test = {"animals": [PromptPair("cat bird", "bird cat bird", " cat", " bird")]}
    for site, width in [("residual", 16), ("mlp", 32)]:
        fit = localize_pairs(model, tokenizer, training, site=site, top_k=4)
        assert fit.width == width
        assert all(p.grad is None for p in model.parameters())
        effects = fit.evaluate_pairs(test, intervention="restore", n_random=1)
        assert len(effects) == 1
        assert effects[0]["recipient"] == "corrupted"
        assert effects[0]["change"] != 0
        assert all(not layer.mlp.down_proj._forward_pre_hooks for layer in model.model.layers)
        assert all(not layer._forward_hooks for layer in model.model.layers)
    corpus_fit = localize(
        model, tokenizer, {"x": ["cat", "bird"], "y": ["two", "one"]}, site="mlp", top_k=2
    )
    assert corpus_fit.width == 32
    assert len(corpus_fit.evaluate_pairs(test, intervention="patch", n_random=0)) == 2
    assert len(corpus_fit.evaluate({"x": prompts}, intervention="steer", n_random=1)) == 2

    # A full-width transplant at every block must recover the donor margin,
    # even with unequal answer lengths and an unrelated recipient prompt.
    aligned = {"q": [PromptPair("cat bird", "bird three", " one cat", " two")]}
    for site, width in [("mlp", 32), ("residual", 16)]:
        full = localize_pairs(model, tokenizer, training, site=site, top_k=2 * width)
        (patch,) = full.evaluate_pairs(aligned, position="all", n_random=0)
        (restore,) = full.evaluate_pairs(
            aligned, intervention="restore", position="all", n_random=0
        )
        if site == "residual":
            assert patch["intervened"] == pytest.approx(restore["baseline"], abs=1e-5)
            assert restore["intervened"] == pytest.approx(patch["baseline"], abs=1e-5)
        else:
            # MLP interventions preserve the recipient's residual bypass.
            assert patch["change"] != 0
        assert not any(p.grad is not None for p in model.parameters())

    # Ranking may use post-norm hidden states. Intervention magnitudes must
    # match the residual block outputs, including with unequal input lengths.
    with torch.no_grad():
        rows = [[1], [2, 3]]
        blocks = collect(model, tokenizer, rows, 2, "residual", "last_token")
        hidden = [
            model(input_ids=torch.tensor([r]), output_hidden_states=True).hidden_states[-1][0, -1]
            for r in rows
        ]
        # Transformers can lazily install its own persistent hooks on the first call.
        before = [dict(layer._forward_hooks) for layer in model.model.layers]
        readout = collect(model, tokenizer, rows, 1, "residual", "hidden_last_token")
        assert [dict(layer._forward_hooks) for layer in model.model.layers] == before
    assert readout.means[0, -1] == pytest.approx(torch.stack(hidden).mean(0).numpy(), abs=1e-5)
    assert readout.edit_mean == pytest.approx(blocks.means[0], abs=1e-6)
    assert abs(readout.edit_mean[-1] - readout.means[0, -1]).max() > 0.01
