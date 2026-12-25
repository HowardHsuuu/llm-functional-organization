import json
from collections import Counter

import pytest
from test_study import Tokenizer, ToyLM

import funcorg as fo


def pairs(n=10, a=1, b=3):
    return [
        {
            "id": f"q{i}",
            "clean": "0 " * i + str(a),
            "corrupted": "0 " * i + str(b),
            "answer": f" {a}",
            "foil": f" {b}",
        }
        for i in range(n)
    ]


def test_manifest_groups_stable_under_reordering(tmp_path):
    rows = pairs(20)
    for i, row in enumerate(rows):
        row["group"] = f"story-{i // 2}"
    path = tmp_path / "test.jsonl"
    path.write_text("\n".join(json.dumps(x) for x in rows), encoding="utf-8")
    prepared = fo.prepare_corpus("reading", path, dev_fraction=0.2)
    assert (
        prepared.manifest == fo.prepare_corpus("reading", reversed(rows), dev_fraction=0.2).manifest
    )
    assert (
        prepared.manifest != fo.prepare_corpus("reading", rows, dev_fraction=0.2, seed=1).manifest
    )
    spec = prepared.network
    assert spec.method == "attribution"
    assert (len(spec.pairs), len(prepared.development), len(spec.test)) == (12, 4, 4)
    assert all(p.answer == " 1" for p in (*spec.pairs, *prepared.development, *spec.test))
    assignments = prepared.manifest["assignments"]
    assert len(assignments) == len(rows)
    assert all(assignments[f"q{i}"] == assignments[f"q{i + 1}"] for i in range(0, len(rows), 2))
    assert not any("clean" in item or "foil" in item for item in assignments.values())
    replay = [{**r, "split": assignments[r["id"]]["split"]} for r in rows]
    manual = fo.prepare_corpus("reading", replay)
    assert manual.network == spec
    assert manual.development == prepared.development


def test_fixed_adaptive_and_transfer_without_holdout(tmp_path):
    data = {"a": pairs(), "b": pairs(a=2, b=4)}
    parts = [fo.prepare_corpus(k, v, dev_fraction=0.2) for k, v in data.items()]
    study = fo.localize(ToyLM(), Tokenizer(), networks=parts, top_k=2)
    validation = study.validate(intervention="patch", metric="accuracy", n_random=0)
    assert len(validation.compare(task_selectivity=True)["pairs"]) == 1
    assert all(row["n_items"] == 2 for row in validation.effects)
    saved = json.loads(validation.save(tmp_path / "report.json").read_text())
    for part in parts:
        assert saved["settings"]["materials"][part.network.name] == part.manifest
        assert "clean" not in json.dumps(saved["settings"]["materials"])
    dev = {x.network.name: x.development for x in parts}
    selected = study.select_k(
        candidates=[1, 2],
        min_effect=0.01,
        intervention="zero",
        metric="accuracy",
        n_random=10,
        seed=8,
    )
    assert len(selected.validate(intervention="zero", n_random=0).effects) == 4
    with pytest.raises(ValueError, match="development"):
        selected.validate(dev)
    specs = [fo.prepare_corpus(k, v, test_fraction=0).network for k, v in data.items()]
    assert all(len(x.pairs) == 10 and not x.test for x in specs)
    study = fo.localize(ToyLM(), Tokenizer(), networks=specs, top_k=1)
    with pytest.raises(ValueError, match="include_self=False"):
        study.validate("localizer_pairs")
    transfer = study.validate(
        "localizer_pairs", include_self=False, intervention="patch", n_random=0
    )
    assert len(transfer.effects) == 2
    assert all(row["n_items"] == 10 for row in transfer.effects)


def test_mixed_localizers_with_one_behavior_format():
    agreement = fo.prepare_corpus("agreement", pairs(6)).network
    addition = fo.prepare_corpus(
        "addition",
        [
            {
                "id": str(i),
                "target": f"high {i}",
                "control": f"low {i}",
                "test": {
                    "clean": f"{i} + 3 =",
                    "corrupted": f"{i} + 4 =",
                    "answer": str(i + 3),
                    "foil": str(i + 4),
                },
            }
            for i in range(6)
        ],
    ).network
    assert agreement.method == "attribution"
    assert addition.method is None  # Inherit the study-wide contrast, defaulting to abs_t.
    assert len(addition.target) == len(addition.control) == len(agreement.pairs) == 4
    assert len(addition.test) == len(agreement.test) == 2
    assert all(isinstance(x, fo.PromptPair) for x in agreement.test + addition.test)
    for item in addition.test:
        for prompt, answer in [(item.clean, item.answer), (item.corrupted, item.foil)]:
            a, _, b, _ = prompt.split()
            assert int(a) + int(b) == int(answer)


def test_manual_contrast_and_choices():
    rows = [
        {"id": "a", "split": "localizer", "target": "a", "control": "b"},
        {"id": "b", "split": "localizer", "target": "c", "control": "d"},
        {
            "id": "c",
            "split": "test",
            "test": {
                "prompt": "q",
                "correct": " yes",
                "incorrect": [" no", " never"],
            },
        },
    ]
    spec = fo.prepare_corpus("math", rows, method="signed_t", domain="formal").network
    assert spec.target == ("a", "c")
    assert spec.control == ("b", "d")
    assert spec.domain == "formal" and spec.method == "signed_t"
    assert spec.test == (fo.Choice("q", (" yes",), (" no", " never")),)
    rows[-1]["test"] = "a held-out text"
    assert fo.prepare_corpus("math", rows).network.test == ("a held-out text",)


@pytest.mark.parametrize(
    "options",
    [
        {"dev_fraction": -0.1},
        {"dev_fraction": 0.8, "test_fraction": 0.2},
        {"test_fraction": 0.99},
        {"test_fraction": float("nan")},
    ],
)
def test_bad_fractions(options):
    with pytest.raises(ValueError, match="fractions|Too few"):
        fo.prepare_corpus("x", pairs(), **options)


def test_duplicate_and_leakage_checks():
    a, b = pairs(2)
    with pytest.raises(ValueError, match="Duplicate id"):
        fo.prepare_corpus("x", [a, a])
    a["split"] = "localizer"
    with pytest.raises(ValueError, match="every record"):
        fo.prepare_corpus("x", [a, b])
    b["split"] = "test"
    with pytest.raises(ValueError, match="multiple splits"):
        fo.prepare_corpus("x", [a, {**b, "group": a["id"]}])
    with pytest.raises(ValueError, match="shared across"):
        fo.prepare_corpus("x", [a, {**b, "corrupted": a["clean"]}])
    with pytest.raises(ValueError, match="automatic fractions"):
        fo.prepare_corpus("x", [a, b], test_fraction=0.2)


def test_invalid_data_errors_are_actionable(tmp_path):
    path = tmp_path / "malformed.jsonl"
    path.write_text("\n{broken\n")
    with pytest.raises(ValueError, match="line 2"):
        fo.prepare_corpus("x", path)
    with pytest.raises(ValueError, match="Supply test"):
        fo.prepare_corpus("x", [{"id": "1", "target": "t", "control": "c"}], test_fraction=0)
    with pytest.raises(ValueError, match="one test format"):
        fo.prepare_corpus("x", [pairs()[0], {**pairs()[1], "foil": None}])
    with pytest.raises(ValueError, match="must differ"):
        fo.prepare_corpus("x", [{**pairs()[0], "answer": " 3"}, pairs()[1]])
    rows = [
        {"id": str(i), "target": f"t{i}", "control": f"c{i}", "test": f"q {i}"} for i in range(2)
    ]
    with pytest.raises(ValueError, match="at least 2"):
        fo.prepare_corpus("x", rows)
    assert len(fo.prepare_corpus("x", rows, method="mean_diff").network.test) == 1
    assert Counter(
        x["split"]
        for x in fo.prepare_corpus("x", rows, method="dim").manifest["assignments"].values()
    ) == {"localizer": 1, "test": 1}


def test_grouped_geometry_with_own_corpus():
    parts = [
        fo.prepare_corpus(name, rows, dev_fraction=0.1, analysis_fraction=0.2)
        for name, rows in (("a", pairs(20)), ("b", pairs(20, a=2, b=4)))
    ]
    for part in parts:
        spec = part.network
        assert len(spec.analysis) == 4 and len(spec.development) == 2
        assert len(spec.pairs) == 10 and len(spec.test) == 4
        assert not set(spec.analysis) & {
            p.clean for p in (*spec.pairs, *spec.test, *part.development)
        }
    study = fo.localize(ToyLM(), Tokenizer(), networks=parts, top_k=2)
    result = study.validate(n_random=0)
    assert result.compare(analysis=True)["geometry"]["sizes"] == {"a": 4, "b": 4}
    explicit = [dict(row, split="localizer" if i < 5 else "test") for i, row in enumerate(pairs())]
    part = fo.prepare_corpus(
        "a", explicit + [{"id": "analysis", "analysis": "independent", "split": "analysis"}]
    )
    assert part.network.analysis == ("independent",)


def test_prepared_contrasts_inherit_study_method_unless_explicit():
    rows = [
        {"id": "a", "split": "localizer", "target": "1", "control": "3"},
        {"id": "b", "split": "localizer", "target": "2", "control": "4"},
        {"id": "c", "split": "test", "test": "5 6"},
    ]
    inferred = fo.prepare_corpus("default", rows)
    explicit = fo.prepare_corpus("pinned", rows, method="abs_t")
    inputs = [inferred, explicit.network]
    default = fo.localize(ToyLM(), Tokenizer(), networks=inputs, top_k=1)
    assert all(n.method == "abs_t" for n in default.networks.values())
    study = fo.localize(ToyLM(), Tokenizer(), networks=inputs, top_k=1, method="signed_t")
    assert study.networks["default"].method == "signed_t"
    assert study.networks["pinned"].method == "abs_t"
