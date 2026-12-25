"""Small in-memory source fixtures for the offline CI suite."""

import json

import pytest

from funcorg import datasets


@pytest.fixture
def cached_presets(tmp_path, monkeypatch):
    import hashlib

    def write(key, contents):
        file = tmp_path / key
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(contents)
        monkeypatch.setitem(datasets._HASHES, key, hashlib.sha256(contents).hexdigest())

    monkeypatch.setenv("FUNCORG_DATA", str(tmp_path))
    for index, file in enumerate(datasets._keys("langloc")):
        lines = ["id,w1,w2,type", f"1,test,{index},S", f"2,control,{index},N"]
        write(file, "\n".join(lines).encode())
    for task in ("subject_verb_agreement", "add_sub_2op_symbolic"):
        config, data = datasets._keys(task)
        spec = {"path": data.split("/")[-1], "force_base_evaluation": task.startswith("subject")}
        rows = [
            {
                "clean_problem": f"{task} good {i}",
                "corrupted_problem": f"{task} bad {i}",
                "clean_correct": " yes",
                "clean_incorrect": " no",
                "corrupted_correct": " no",
                "corrupted_incorrect": " yes",
                "template_id": i // 2,
            }
            for i in range(40)
        ]
        write(config, json.dumps({task: spec}).encode())
        write(data, json.dumps(rows).encode())
    return write
