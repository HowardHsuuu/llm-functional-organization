"""Add a third network. First run funcorg-data language multiple_demand code_loop."""

from quickstart import demo_specs, tiny_model, vocabulary

import funcorg as fo


def main():
    language, arithmetic = demo_specs()
    code = fo.prepare_network("code", pool="code_loop", limit=8, analysis_fraction=0.2)
    specs = [language, arithmetic, code]
    model, tokenizer = tiny_model(vocabulary(language, arithmetic, code.network))

    # 1. Localize anew on this checkpoint.
    study = fo.localize(model, tokenizer, networks=specs, site="mlp", top_k=8)
    # 2. Intervene on each network during all three held-out tasks.
    validation = study.validate(intervention="mean", n_random=2, seed=7)
    print("Random weights. Demonstration only.")
    for row in validation.effects:
        if row["network"] == row["task"]:
            print(row["network"], "on-task drop", round(row["drop"], 4))
    # 3. Compare each unordered pair once. Include RSA on reserved texts in the report.
    result = validation.compare(task_selectivity=True)
    print(len(validation.effects), "directed effects and", len(result["pairs"]), "network pairs")
    for pair in result["pairs"]:
        a, b = pair["a"], pair["b"]
        effects = pair["task_selectivity"]["raw"]
        print(
            f"{a} / {b}   Jaccard {pair['jaccard']:.3f}   "
            f"{a} -> {b} {pair['a_to_b']:.4f}   {b} -> {a} {pair['b_to_a']:.4f}"
        )
        print(
            f"  Own minus other drop   {a} {effects['a_preference']:.4f}   "
            f"{b} {effects['b_preference']:.4f}"
        )
    print("Saved", validation.save("outputs/networks.json", analysis=True, task_selectivity=True))


if __name__ == "__main__":
    main()
