"""Prepare a grouped split per task from two cached paired corpora."""

import json
from pathlib import Path

from quickstart import tiny_model, vocabulary

import funcorg as fo


def main():
    data = fo.load_modularity_tasks(
        "subject_verb_agreement", "add_sub_2op_symbolic", limit=16, seed=42
    )
    output = Path("outputs")
    output.mkdir(exist_ok=True)
    for part in data:
        net = part.network
        print(
            net.name, net.method, len(net.pairs or net.target), "localizer,", len(net.test), "test"
        )
        (output / f"{net.name}.split.json").write_text(
            json.dumps(part.manifest, indent=2) + "\n", encoding="utf-8"
        )

    model, tokenizer = tiny_model(vocabulary(*(part.network for part in data)))
    study = fo.localize(model, tokenizer, networks=data, site="mlp", top_k=4)
    validation = study.validate(
        intervention="patch",
        position="last_prompt",
        metric="accuracy",
        n_random=2,
    )
    path = validation.save(output / "one_corpus.json", task_selectivity=True)
    print("Random weights. Demonstration only. Saved", path)


if __name__ == "__main__":
    main()
