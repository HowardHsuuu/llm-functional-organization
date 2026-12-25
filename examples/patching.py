"""Localize with attribution patching, then intervene on entirely new prompt pairs."""

from quickstart import demo_specs, tiny_model, vocabulary

import funcorg as fo


def main():
    specs = demo_specs()
    model, tokenizer = tiny_model(vocabulary(*specs))
    study = fo.localize(model, tokenizer, networks=specs, method="attribution", top_k=6, site="mlp")
    print("Random weights. Example output only.")
    for kind in ("patch", "restore"):
        result = study.validate(intervention=kind, metric="margin", seed=42, n_random=3)
        print(kind, result.settings["direction"], result.matrix(adjusted=True))
        print("Saved", result.save(f"outputs/{kind}.json", task_selectivity=True))


if __name__ == "__main__":
    main()
