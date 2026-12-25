"""Validate research source adapters and offline defaults without using third-party texts."""

import hashlib
import io
import json
from collections import Counter
from zipfile import ZipFile

import pytest

import funcorg as fo
from funcorg import datasets


def test_index_and_explicit_downloads(tmp_path, monkeypatch):
    assert Counter(fo.modularity_tasks().values()) == {"Lan": 8, "MD": 20, "ToM": 9, "phys": 9}
    assert len(datasets._keys("modularity")) == 50
    assert set(datasets._keys("modularity")).union(*datasets._COLLECTIONS.values()) == set(
        datasets._HASHES
    )
    calls = []

    def fetch(request, timeout):
        calls.append(request.full_url)
        return io.BytesIO(b"test")

    monkeypatch.setattr(datasets.urllib.request, "urlopen", fetch)
    monkeypatch.setenv("FUNCORG_DATA", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="funcorg-data"):
        fo.preset("language")
    with pytest.raises(ValueError, match="Unknown dataset"):
        fo.download_corpora("tomloc", "../oops")
    assert not calls
    with pytest.raises(ValueError, match="SHA-256"):
        fo.download_corpora("tomloc")
    assert not list(tmp_path.iterdir())
    monkeypatch.setitem(datasets._HASHES, "tom.zip", hashlib.sha256(b"test").hexdigest())
    (path,) = fo.download_corpora("tomloc", "tomloc")
    assert path.read_bytes() == b"test"
    assert path.stat().st_mode & 0o077 == 0
    assert fo.download_corpora("tomloc") == (path,)
    path.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256"):
        fo.materials.tomloc()
    with pytest.raises(ValueError, match="SHA-256"):
        fo.download_corpora("tomloc")
    assert calls == [datasets._url("tom.zip")] * 2
    assert path.read_bytes() == b"corrupted"


def test_preset_subsetting_and_provenance(cached_presets):
    full = fo.preset("language")
    small = fo.preset("language", limit=4)
    assert small == fo.preset("language", limit=4)
    assert small.test == full.test[:4] and small.pairs == full.pairs[:4]
    assert len(small.target) == len(small.control) == 4
    assert not set(small.test) & set(full.pairs)
    assert not set(full.analysis) & {p.clean for p in full.test + full.pairs}
    assert "good 1" not in json.dumps(full.provenance)
    assert full.provenance["task"] == "subject_verb_agreement"
    assert fo.preset("language", test=["override"]).provenance["overrides"] == ["test"]


def test_modularity_grouping_and_filter(cached_presets, tmp_path):
    name = "subject_verb_agreement"
    _, file = datasets._keys(name)
    rows = json.loads((tmp_path / file).read_text())
    reverse = dict(rows[0], clean_problem=rows[0]["corrupted_problem"], corrupted_problem="xx")
    tie = dict(rows[1], clean_correct=" no", corrupted_incorrect=" no")
    cached_presets(file, json.dumps(rows + [reverse, tie]).encode())
    data = fo.load_modularity(name, dev_fraction=0.2, chat=lambda s: "wrapped " + s)
    assert data.manifest["domain_code"] == "Lan"
    assert data.network.domain == fo.catalog()[name]["domain"] == "language"
    assert data.network.method == "attribution"
    assert data.manifest["skipped"] == {"duplicate_prompts": 1, "tied_answers": 1}
    assert (len(data.network.pairs), len(data.network.test), len(data.development)) == (24, 8, 8)
    assert all(p.clean.startswith(name) and p.answer == " yes" for p in data.network.pairs)
    splits = {}
    for entry in data.manifest["assignments"].values():
        assert splits.setdefault(entry["group"], entry["split"]) == entry["split"]
    assert len(splits) == 20
    assert fo.load_modularity(name, test_fraction=0).network.test == ()
    assert data.network.provenance == data.manifest
    assert data.network.pairs[0].clean not in json.dumps(data.manifest)
    with pytest.raises(ValueError, match="Unknown paired"):
        fo.load_modularity("other")
    rows[0]["corrupted_correct"] = " yes"
    cached_presets(file, json.dumps(rows).encode())
    with pytest.raises(ValueError, match="Non-reversing"):
        fo.modularity_records(name)


def test_modularity_uses_side_specific_config(cached_presets):
    name = "add_sub_2op_symbolic"
    config, data = datasets._keys(name)
    options = {
        "path": data.split("/")[-1],
        "prefix": "start ",
        "concatenation": "?",
        "suffix": "{correct_answer} or {incorrect_answer}",
    }
    cached_presets(config, json.dumps({name: options}).encode())
    row = fo.modularity_records(name, chat=lambda s: f"<{s}>")[0]
    assert row["clean"] == f"<start {name} good 0?  yes or  no>"
    assert row["corrupted"] == f"<start {name} bad 0?  no or  yes>"
    assert (row["answer"], row["foil"]) == (" yes", " no")


def test_bigtom_and_archive_contrasts(cached_presets):
    row = [
        "A. B. C. Initial belief. Event.",
        "aware",
        "unaware",
        "",
        "",
        "Where?",
        "",
        "",
        "here",
        "",
        "",
        "there",
    ]
    cached_presets(datasets._keys("bigtom")[0], ";".join(row).encode())
    (pair,) = fo.materials.bigtom_pairs()
    assert pair.clean == "A. B. C. Event. aware\nQuestion: Where?\nAnswer:"
    assert "unaware" in pair.corrupted
    assert (pair.answer, pair.foil) == (" here", " there")
    data = io.BytesIO()
    with ZipFile(data, "w") as archive:
        archive.writestr(
            "corpus/crowd-enVent_generation.tsv", "hidden_emo_text\tprolific_id\nEvent\texcluded\n"
        )
        for i in range(1, 11):
            for side in "bp":
                archive.writestr(f"tomloc/{i}{side}_story.txt", f"{side}\n{i}")
                archive.writestr(f"tomloc/{i}{side}_question.txt", "Correct?\n\nTrue False")
    cached_presets("crowd.zip", data.getvalue())
    cached_presets("tom.zip", data.getvalue())
    assert "excluded" not in str(fo.materials.envent())
    assert fo.materials.tomloc()["false_photograph"][0] == "p 1"
    assert fo.materials.tomloc(questions=True)["false_belief"][0] == "b 1\nQuestion: Correct?"


def test_independent_choice_benchmarks(cached_presets):
    import csv

    row = {
        "Question": "q",
        "Answer": "B",
        "A": "x",
        "B": "y",
        "C": "z",
        "D": "w",
        "Level": "Level 1",
    }
    cached_presets(datasets._keys("math")[0], json.dumps(row).encode())
    assert fo.materials.math_mc(level=2) == ()
    assert fo.materials.math_mc()[0].incorrect == (" A", " C", " D")
    for key in datasets._keys("blimp"):
        cached_presets(
            key,
            json.dumps(
                {
                    "one_prefix_prefix": "test",
                    "one_prefix_word_good": "ok",
                    "one_prefix_word_bad": "bad",
                }
            ).encode(),
        )
    assert fo.materials.blimp() == (fo.Choice("test", " ok", " bad"),) * 2
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["story", "question", "qTypeTomOrNot", "answer", "cands", "correct"])
    for condition in ("True", "False"):
        writer.writerow(["story", "q", condition, "y", '["x","y"]', "1"])
    cached_presets(datasets._keys("tomi")[0], buf.getvalue().encode())
    assert len(fo.materials.tomi(mental_only=False)) == 2
    assert fo.materials.tomi() == (fo.Choice("story\nQuestion: q\nAnswer:", " y", " x"),)


def test_math_difficulty_matches_subjects(cached_presets):
    rows = [
        {"Type": subject, "Question": name, "Level": f"Level {level}"}
        for subject, name, level in [
            ("A", "x", 1),
            ("A", "y", 5),
            ("A", "z", 5),
            ("B", "u", 1),
            ("B", "v", 5),
            ("C", "w", 5),
            ("B", "v", 5),
        ]
    ]
    cached_presets(datasets._keys("math")[0], "\n".join(map(json.dumps, rows)).encode())
    groups = fo.materials.math_difficulty()
    assert len(groups["hard"]) == len(groups["easy"]) == 2
    assert dict(zip(groups["easy"], groups["hard"], strict=True))["u"] == "v"
    assert "w" not in groups["hard"]


def test_scenario_reuse_with_different_contexts(cached_presets, tmp_path):
    name = "add_sub_2op_symbolic"
    _, file = datasets._keys(name)
    rows = json.loads((tmp_path / file).read_text())
    rows[0]["first_scenario"] = rows[1]["second_scenario"] = "same event"
    cached_presets(file, json.dumps(rows).encode())
    assert fo.load_modularity(name).manifest["skipped"]["shared_scenarios"] == 1
    assert len(fo.load_modularity(name, test_fraction=0).network.pairs) == 40


def test_joint_loader_excludes_shared_prompts_before_splitting(cached_presets, tmp_path):
    a, b = "subject_verb_agreement", "add_sub_2op_symbolic"
    _, file = datasets._keys(b)
    rows = json.loads((tmp_path / file).read_text())
    rows[4]["corrupted_problem"] = f"{a} good 0"
    cached_presets(file, json.dumps(rows).encode())
    left, right = fo.load_modularity_tasks(a, b)
    for part in (left, right):
        assert part.manifest["skipped"]["cross_task_prompts"] == 1
        assert len(part.manifest["assignments"]) == 39
        for p in part.network.pairs + part.network.test:
            assert f"{a} good 0" not in (p.clean, p.corrupted)
    assert left.network == fo.load_modularity_tasks(a, b)[0].network
    with pytest.raises(ValueError, match="distinct"):
        fo.load_modularity_tasks(a, a)
