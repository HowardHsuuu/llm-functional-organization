"""Offline integration check for a complete, explicitly downloaded cache."""

import json

import funcorg as fo


def check_catalog():
    entries = fo.catalog()
    for name, info in entries.items():
        formats = info["formats"]
        if formats == ("contrast",):
            part = fo.prepare_network("check", localizer=name, test="blimp")
        elif formats == ("choice",):
            part = fo.prepare_network("check", localizer="langloc", pool=name, dev_fraction=0.1)
        else:
            part = fo.prepare_network("check", pool=name, dev_fraction=0.1)
        assert part.network.test and (part.network.target or part.network.pairs)
        assert part.manifest["available"][name] > 0
        if formats != ("contrast",):
            assert part.development
    for domain in sorted({v["domain"] for v in entries.values()}):
        paired = [k for k, v in fo.catalog(domain).items() if v["formats"] == ("pair",)]
        if paired:
            pooled = fo.prepare_network(domain, pool=paired, dev_fraction=0.1)
            audit = pooled.manifest
            assert len(audit["assignments"]) + len(audit["excluded_shared_ids"]) == sum(
                audit["available"].values()
            )
            print(
                domain,
                "pooled pairs",
                len(audit["assignments"]),
                "excluded",
                len(audit["excluded_shared_ids"]),
            )
    print("Checked", len(entries), "catalog sources")


def main():
    check_catalog()
    readers = fo.materials
    for name in fo.presets():
        spec = fo.preset(name)
        assert not set(spec.target) & set(spec.control)
        assert spec.development and spec.domain == name
        prompts = [
            text
            for p in (*spec.pairs, *spec.development, *spec.test)
            for text in (p.clean, p.corrupted)
        ]
        assert len(set(prompts)) == len(prompts)
        assert not set(prompts) & set(spec.analysis)
        assert all(p.answer != p.foil for p in (*spec.pairs, *spec.test))
        print(name, "contrast", len(spec.target), len(spec.control), "test", len(spec.test))

    lang = readers.language()
    assert all(len(items) == 240 for items in lang.values())
    assert all(len(text.split()) == 12 for items in lang.values() for text in items)
    assert all(len(v) == 10 for v in readers.tomloc(questions=True).values())
    assert all(len(v) == 10 for v in readers.pain().values())
    assert len(readers.bigtom_pairs()) == 200
    assert len(readers.envent()["emotion"]) == 6564
    assert len(readers.blimp()) == 2000
    assert len(readers.tomi()) == 564 and len(readers.tomi(mental_only=False)) == 1861
    assert len(readers.math_mc()) == 4914
    difficulty = readers.math_difficulty()
    assert len(difficulty["hard"]) == len(difficulty["easy"]) > 0
    assert not set(difficulty["hard"]) & set(difficulty["easy"])
    print("Matched MATH questions per level", len(difficulty["hard"]))

    counts = {}
    tasks = fo.modularity_tasks()
    catalog = fo.catalog()
    joint = fo.load_modularity_tasks(*tasks, dev_fraction=0.1)
    seen = set()
    for part in joint:
        task = part.network.name
        for pair in (*part.network.pairs, *part.development, *part.network.test):
            assert pair.clean not in seen and pair.corrupted not in seen
            seen.update((pair.clean, pair.corrupted))
        audit = part.manifest
        assert part.network.domain == catalog[task]["domain"]
        assert audit["domain_code"] == tasks[task]
        assert audit["raw"] == audit["usable"] + sum(audit["skipped"].values())
        assert len(audit["assignments"]) == audit["usable"]
        assert part.network.test and part.development and part.network.pairs
        assert all(
            p.answer != p.foil for p in (*part.network.pairs, *part.development, *part.network.test)
        )
        transfer = fo.load_modularity(task, test_fraction=0)
        assert not transfer.network.test and len(transfer.network.pairs) >= audit["usable"]
        counts[task] = [audit["raw"], audit["usable"], len(transfer.network.pairs)]
    print("Paired tasks, raw, split-ready and transfer-only pairs")
    print(json.dumps(counts, indent=2))
    print("Checked", len(counts), "tasks")


if __name__ == "__main__":
    main()
