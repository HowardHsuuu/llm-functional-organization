"""Exercise role assignment, pooled curation and local readers without live downloads."""

import io
import json
import sys
from collections import Counter
from zipfile import ZipFile

import pytest

import funcorg as fo
from funcorg import datasets

A, B = "blimp_adjunct_island", "blimp_wh_island"
PAIR = "subject_verb_agreement"


@pytest.fixture
def blimp_sources(cached_presets):
    for name in (A, B):
        lines = [
            json.dumps(
                {
                    "sentence_good": f"{name} good {i}",
                    "sentence_bad": f"{name} bad {i}",
                    "UID": name,
                    "pairID": str(i),
                }
            )
            for i in range(20)
        ]
        cached_presets(datasets._keys(name)[0], "\n".join(lines).encode())
    return cached_presets


def test_discovery_is_offline(monkeypatch, capsys):
    assert set(fo.catalog()) == set(datasets._COLLECTIONS) | set(fo.modularity_tasks())
    language = fo.catalog("language")
    assert language[PAIR]["formats"] == ("pair",)
    assert language["langloc"]["formats"] == ("contrast",)
    assert language[A]["formats"] == ("contrast", "choice")
    assert language[B]["source_files"] == datasets.provenance(B)
    with pytest.raises(ValueError, match="Unknown domain"):
        fo.catalog("unknown")
    monkeypatch.setattr(sys, "argv", ["funcorg-data", "--list", "--domain", "language"])
    datasets.main()
    output = capsys.readouterr().out
    assert all(k in output for k in language)
    assert "exploretom" not in output


def test_same_sources_separate_and_pooled(blimp_sources):
    separate = fo.prepare_network("syntax", localizer=A, test=B)
    assert len(separate.network.target) == len(separate.network.test) == 20
    assert all(t.startswith(A) for t in separate.network.target)
    assert all(B in q.prompt for q in separate.network.test)
    assert all(q.correct[0].strip() + ") " + B + " good" in q.prompt for q in separate.network.test)
    assert separate.network.domain == "language"
    assert separate.network.provenance == separate.manifest
    assert " good " not in json.dumps(separate.manifest)

    def curate(rows):
        assert len(rows) == 40
        for row in rows:
            i = int(row["id"].split("/")[-1])
            if i < 12:
                yield {**row, "group": str(i)}

    part = fo.prepare_network("syntax", pool=[A, B], curate=curate, dev_fraction=0.2)
    assert len(part.network.test) == len(part.development) == 6
    assert len(part.network.target) == len(part.network.control) == 12
    assignments = part.manifest["assignments"]
    assert len(assignments) == 24
    for i in range(12):
        assert assignments[f"{A}/{i}"]["split"] == assignments[f"{B}/{i}"]["split"]
    again = fo.prepare_network("syntax", pool=[B, A], curate=curate, dev_fraction=0.2)
    assert again.manifest == part.manifest
    assert part.manifest["available"] == {A: 20, B: 20}
    assert part.manifest["curated"]


def test_roles_and_separate_localizer(blimp_sources):
    part = fo.prepare_network("name", localizer="langloc", development=A, test=B, analysis=PAIR)
    assert len(part.network.analysis) == 40
    assert len(part.network.test) == len(part.development) == 20
    assert all(A in item.prompt for item in part.development)
    mixed = fo.prepare_network("name", localizer="langloc", pool=[A, B], dev_fraction=0.25)
    assert (len(mixed.development), len(mixed.network.test)) == (10, 30)
    assert mixed.network.target == part.network.target
    paired = fo.prepare_network("name", localizer=PAIR, test=[A, B])
    assert paired.network.method == "attribution"
    assert len(paired.network.pairs) == len(paired.network.test) == 40
    assert all(isinstance(t, fo.Choice) for t in paired.network.test)


def test_pooled_pairs_grouped_transfer_and_test(cached_presets):
    tasks = [PAIR, "add_sub_2op_symbolic"]
    part = fo.prepare_network("model", pool=tasks, dev_fraction=0.1)
    assert part.network.method == "attribution"
    assert part.network.domain is None
    assert len(part.network.test) == 16
    assignments = part.manifest["assignments"]
    assert Counter(a["split"] for a in assignments.values()) == {
        "test": 16,
        "localizer": 56,
        "development": 8,
    }
    for task in tasks:
        assert assignments[task + "/0"] == assignments[task + "/1"]
    transfer = fo.prepare_network("model", pool=tasks, test_fraction=0)
    assert not transfer.network.test and len(transfer.network.pairs) == 80


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"pool": ["langloc"]}, "lacks test items"),
        ({"localizer": A, "test": [PAIR, B]}, "one test format"),
        ({"localizer": "langloc", "test": A, "dev_fraction": 0.1}, "require a pool"),
        ({"test": B}, "localizer or a pool"),
        ({"localizer": "langloc", "pool": B, "test": A}, "explicit development/test"),
        ({"localizer": A, "pool": B, "test_fraction": 0.1}, "dev_fraction alone"),
        ({"localizer": PAIR, "test": PAIR}, "each dataset once"),
        ({"localizer": PAIR, "test": A, "method": "signed_t"}, "cannot localize"),
        ({"localizer": "missing", "test": A}, "dataset IDs"),
        ({"pool": [A, B], "curate": lambda r: r + r}, "unique catalog IDs"),
        ({"pool": [A, B], "curate": lambda r: r[:1]}, "every record"),
        (
            {
                "localizer": A,
                "test": B,
                "curate": lambda rows: [{**r, "group": "same"} for r in rows],
            },
            "group spans",
        ),
        (
            {
                "localizer": A,
                "test": B,
                "curate": lambda rows: [{**r, "target": r["target"].replace(B, A)} for r in rows],
            },
            "Shared stimulus",
        ),
    ],
)
def test_invalid_plans_and_overlap(blimp_sources, options, error):
    with pytest.raises(ValueError, match=error):
        fo.prepare_network("check", **options)


def test_math_questions_cannot_appear_in_two_roles(cached_presets):
    data = [
        json.dumps(
            {
                "Level": f"Level {level}",
                "Question": f"Q{i}-{level}",
                "Type": "algebra",
                "Answer": "A",
                **{x: x for x in "ABCD"},
            }
        )
        for i in range(4)
        for level in (1, 3, 5)
    ]
    cached_presets(datasets._keys("math")[0], "\n".join(data).encode())
    with pytest.raises(ValueError, match="Shared stimulus"):
        fo.prepare_network("math", localizer="math_difficulty", test="math")


def test_rated_envent_events_reserved_and_ambiguous_events_removed(cached_presets):
    content = io.BytesIO()
    with ZipFile(content, "w") as archive:
        archive.writestr(
            "corpus/crowd-enVent_generation.tsv",
            "text_id\temotion\thidden_emo_text\tprolific_id\n"
            "1\tjoy\tA\tprivate\n2\tjoy\tB\tprivate\n3\tfear\tC\tprivate\n"
            "4\tjoy\tB\tprivate\n5\tjoy\tD\tprivate\n6\tfear\tD\tprivate\n",
        )
        archive.writestr("corpus/crowd-enVent_validation.tsv", "text_id\n2\n2\n")
    cached_presets("crowd.zip", content.getvalue())
    part = fo.prepare_network("emotion", localizer="envent", test="envent_validation")
    assert len(part.network.target) == 2 and len(part.network.test) == 1
    assert "Context: B" in part.network.test[0].prompt
    assert "private" not in repr(part)


def test_parquet_benchmarks(cached_presets):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    def write(name, rows):
        out = io.BytesIO()
        pq.write_table(pa.Table.from_pylist(rows), out)
        cached_presets(datasets._keys(name)[0], out.getvalue())

    write(
        "prontoqa",
        [
            {
                "context": "Facts",
                "question": "True?",
                "options": ["A) True", "B) False"],
                "answer": "B",
                "chain_of_thought": "secret",
            }
        ],
    )
    write(
        "arc_challenge",
        [
            {
                "question": "Q?",
                "choices": {"label": ["1", "2", "3"], "text": ["a", "b", "c"]},
                "answerKey": "3",
            }
        ],
    )
    story = {
        "infilled_story": "Story",
        "sprop=is_false_belief_story_1st": True,
        "sprop=is_false_belief_story_1st_and_2nd": False,
        "expected_answers": ["Long true", "True"],
        "wrong_answers": ["Long true", "False"],
    }
    write("exploretom", [{**story, "cleaned_question": str(i)} for i in range(2)])
    rows = fo.catalog_records("prontoqa", "arc_challenge", "exploretom")
    assert rows[0]["test"]["correct"] == " B" and "secret" not in repr(rows)
    assert rows[1]["test"]["correct"] == " C"
    assert rows[2]["group"] == rows[3]["group"]
    assert all("Long true" not in r["test"]["prompt"] for r in rows[2:])


def test_shared_stimuli_pruned_before_pool_split(blimp_sources):
    def overlap(rows):
        rows[20]["target"] = rows[0]["target"]
        return rows

    part = fo.prepare_network("x", pool=[A, B], curate=overlap)
    assert len(part.manifest["assignments"]) == 38
    assert part.manifest["excluded_shared_ids"] == [A + "/0", B + "/0"]
    assert not set(part.manifest["assignments"]) & set(part.manifest["excluded_shared_ids"])
    assert len(part.network.test) == 8


def test_pooled_analysis_and_limits(blimp_sources):
    options = {"pool": [A, B], "dev_fraction": 0.1, "analysis_fraction": 0.1}
    full = fo.prepare_network("syntax", **options)
    small = fo.prepare_network("syntax", **options, limit=3)
    assert len(full.network.target) == 24
    assert len(full.network.test) == 8
    assert len(full.network.analysis) == len(full.development) == 4
    assert (
        len(small.network.target) == len(small.network.control) == len(small.network.analysis) == 3
    )
    assert len(small.network.test) == len(small.development) == 3
    assert small.development == small.network.development
    assert len(small.manifest["assignments"]) == 12
    assert all(
        full.manifest["assignments"][k] == a for k, a in small.manifest["assignments"].items()
    )
    mixed = fo.prepare_network("syntax", localizer="langloc", **options)
    assert len(mixed.network.test) == 32
    assert len(mixed.network.analysis) == len(mixed.development) == 4
    with pytest.raises(ValueError, match="analysis_fraction"):
        fo.prepare_network("syntax", analysis=PAIR, **options)
    with pytest.raises(ValueError, match="limit"):
        fo.prepare_network("syntax", limit=0, **options)
    with pytest.raises(ValueError, match="fractions"):
        fo.prepare_network("syntax", pool=A, dev_fraction=0.4, analysis_fraction=0.4)


def test_passthrough_and_mixed_methods(blimp_sources):
    from examples.quickstart import tiny_model, vocabulary

    pooled = fo.prepare_network(
        "syntax", localizer="langloc", pool=[A, B], dev_fraction=0.2, limit=4
    )
    specific = fo.prepare_network("contrast", localizer=B, test=PAIR, method="mean_diff", limit=4)
    arithmetic = fo.preset("multiple_demand", limit=4)
    model, tok = tiny_model(vocabulary(pooled.network, specific.network, arithmetic))
    study = fo.localize(
        model, tok, networks=[pooled, arithmetic], site="mlp", top_k=8, method="signed_t"
    )
    assert study.sizes == {"syntax": 8, "multiple_demand": 8}
    assert all(n.method == "signed_t" for n in study.networks.values())
    assert study.settings["materials"]["syntax"]["method"] == "signed_t"
    assert pooled.manifest["method"] == "abs_t"
    result = study.validate(metric="accuracy", n_random=1)
    assert len(result.effects) == 4 and len(result.compare()["pairs"]) == 1
    with pytest.raises(ValueError, match="PromptPair"):
        study.validate(intervention="patch")
    with pytest.raises(ValueError, match="analysis texts"):
        result.compare(analysis=True)
    with pytest.raises(fo.NoEligibleSize):
        study.select_k(candidates=[2, 8], min_effect=100, metric="accuracy", n_random=1)
    per_method = fo.localize(
        model, tok, networks=[specific, arithmetic], top_k=3, method="signed_t"
    )
    assert per_method.networks["contrast"].method == "mean_diff"
    assert per_method.networks["multiple_demand"].method == "signed_t"


def test_localizer_only_and_later_tests(cached_presets):
    from examples.quickstart import tiny_model, vocabulary

    part = fo.prepare_network("reading", localizer="langloc", limit=3)
    other = fo.preset("multiple_demand", limit=3)
    language = fo.preset("language", limit=3)
    model, tok = tiny_model(vocabulary(part.network, other, language))
    study = fo.localize(model, tok, networks=[part, other], top_k=3)
    assert study.overlap()[0]["size_a"] == 3
    with pytest.raises(ValueError, match="held-out test items.*reading"):
        study.validate()
    late = study.validate({"reading": language.test, other.name: other.test}, n_random=0)
    assert len(late.effects) == 4
