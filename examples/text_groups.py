"""Run the lower-level corpus interface on three groups of texts."""

from quickstart import demo_specs, tiny_model

from funcorg import localize


def main():
    language, math = demo_specs()
    localizer = {"sentences": language.target, "nonwords": language.control, "hard": math.target}
    held_out = {s.name: s.analysis for s in (language, math)}
    model, tokenizer = tiny_model(localizer, held_out)
    study = localize(model, tokenizer, localizer, top_k=4, batch_size=2)
    print("Random weights. These numbers only check the installation.")
    effects = study.evaluate(held_out, n_random=3, seed=42)
    print(f"{'network':<15} {'corpus':<15} {'NLL increase':>13} {'random mean':>13}")
    for row in effects:
        print(
            f"{row['network']:<15} {row['task']:<15} "
            f"{row['drop']:>13.5f} {row['random_mean_drop']:>13.5f}"
        )
    for pair in study.overlap():
        print(f"{pair['a']} / {pair['b']}   Jaccard {pair['jaccard']:.3f}")
    print("Saved", study.save("outputs/text_groups.json", effects=effects))


if __name__ == "__main__":
    main()
