"""Hold the target fixed and vary either the control corpus or ranking method."""

from quickstart import demo_specs, tiny_model

from funcorg import Contrast, localize


def main():
    language, math = demo_specs()
    # Derive a numbers-only control from the same worked equations.
    numbers = [
        " ".join(
            word.rstrip("?") for word in text.split() if word.rstrip("?").lstrip("-").isdigit()
        )
        for text in math.target
    ]
    corpora = {"hard": math.target, "easy": math.control, "number_list": numbers}
    held_out = {s.name: s.analysis for s in (language, math)}
    model, tokenizer = tiny_model(corpora, held_out)
    study = localize(
        model,
        tokenizer,
        corpora,
        site="mlp",
        contrasts={
            "difficulty": Contrast("hard", "easy", method="signed_t"),
            "format": Contrast("hard", "number_list", method="signed_t"),
            "magnitude": Contrast("hard", "easy", method="abs_t"),
            "pooled": Contrast("hard", ("easy", "number_list"), method="mean_diff"),
        },
        top_k=8,
    )
    print("Random weights. Example output only.")
    effects = []
    for kind, alpha in [("mean", 1), ("zero", 1), ("steer", -0.5), ("steer", 0.5)]:
        effects.extend(study.evaluate(held_out, intervention=kind, alpha=alpha, n_random=2, seed=8))
    for row in study.overlap():
        print(row["a"], row["b"], round(row["jaccard"], 3))
    print("Saved", study.save("outputs/contrasts.json", effects=effects))


if __name__ == "__main__":
    main()
