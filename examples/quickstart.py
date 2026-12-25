"""Run the README study on a tiny, randomly initialized GPT-2 without downloading weights."""

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

import funcorg as fo


def main():
    networks = demo_specs()
    model, tokenizer = tiny_model(vocabulary(*networks))
    study = fo.localize(model, tokenizer, networks=networks, site="mlp", top_k=8)
    validation = study.validate(intervention="mean", metric="margin", n_random=5)
    pair = validation.compare(task_selectivity=True)["pairs"][0]

    print("Random weights. Use these numbers only to check the workflow.")
    print(f"Jaccard overlap: {pair['jaccard']:.3f}")
    cells = pair["task_selectivity"]["adjusted"]
    print("Margin drop after subtracting layer-matched random edits (nats)")
    print(f"{'Edited network':<24}{'Agreement':>12}{'Arithmetic':>12}")
    for label in ("a", "b"):
        print(f"{pair[label]:<24}{cells[label + '_to_a']:>12.4f}{cells[label + '_to_b']:>12.4f}")
    print("Saved", validation.save("outputs/quickstart.json", task_selectivity=True))


def tiny_model(*extra_corpora):
    """Construct a real GPT-2 forward pass with a local word-level vocabulary."""
    words = sorted(
        {
            word
            for data in extra_corpora
            for group in data.values()
            for text in group
            for word in text.split()
        }
    )
    vocab = {word: i for i, word in enumerate(["[UNK]", "[PAD]", *words])}
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]"
    )
    config = GPT2Config(
        vocab_size=len(tokenizer),
        n_positions=512,
        n_layer=2,
        n_head=2,
        n_embd=16,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=None,
        eos_token_id=None,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = GPT2LMHeadModel(config)
    return model, tokenizer


def vocabulary(*specs):
    """Include every token in the offline model's vocabulary. No model fitting occurs."""
    words = []
    for spec in specs:
        words.extend([*spec.target, *spec.control, *spec.analysis])
        for item in (*spec.pairs, *spec.development, *spec.test):
            if isinstance(item, fo.PromptPair):
                words.extend([item.clean, item.corrupted, item.answer])
                if item.foil is not None:
                    words.append(item.foil)
            elif isinstance(item, fo.Choice):
                words.append(item.prompt)
                for options in (item.correct, item.incorrect):
                    words.extend([options] if isinstance(options, str) else options)
            else:
                words.append(item)
    return {"examples": words}


def demo_specs():
    """Use a small, repeatable subset of the cached materials."""
    return [fo.preset(name, limit=8) for name in ("language", "multiple_demand")]


if __name__ == "__main__":
    main()
