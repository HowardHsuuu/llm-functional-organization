import json
from dataclasses import replace
from itertools import combinations

import pytest
from test_workflow import fit, specs

import funcorg as fo


def test_on_task_selectivity_and_domain_transfer_are_distinct(tmp_path):
    study = fit(top_k=1)
    validation = study.validate(intervention="zero", metric="accuracy", n_random=0)
    base = validation.compare()
    report = validation.compare(task_selectivity=True)
    assert base["domain_stats"] == report["domain_stats"]
    assert validation.specificity["difference"] == 0
    assert "task_selectivity" not in base["pairs"][0]
    assert [(pair["a"], pair["b"]) for pair in report["pairs"]] == list(combinations("abc", 2))
    for pair in report["pairs"]:
        result = pair["task_selectivity"]
        assert result["adjusted"] is None
        assert result["raw"] == {
            "a_to_a": 1,
            "a_to_b": 0,
            "b_to_a": 0,
            "b_to_b": 1,
            "a_preference": 1,
            "b_preference": 1,
            "interaction": 2,
        }
    saved = validation.save(tmp_path / "study.json", task_selectivity=True)
    assert json.loads(saved.read_text())["comparison"] == report


@pytest.mark.parametrize("direction, sign", [("drop", 1), ("change", -1)])
def test_selectivity_control_adjustment_and_direction(direction, sign):
    study = fit(specs()[:2], top_k=1)
    validation = study.validate(
        intervention="zero", metric="accuracy", direction=direction, n_random=12, seed=42
    )
    pair = validation.compare(task_selectivity=True)["pairs"][0]
    result = pair["task_selectivity"]
    assert result["direction"] == direction
    for row in validation.effects:
        cell = row["network"] + "_to_" + row["task"]
        assert result["raw"][cell] == row[direction]
        assert result["adjusted"][cell] == pytest.approx(
            sign * (row["drop"] - sum(row["random_drops"]) / 12)
        )
    for values in (result["raw"], result["adjusted"]):
        assert values["a_preference"] == pytest.approx(values["a_to_a"] - values["a_to_b"])
        assert values["b_preference"] == pytest.approx(values["b_to_b"] - values["b_to_a"])
        assert values["interaction"] == pytest.approx(
            values["a_preference"] + values["b_preference"]
        )


def test_disjoint_units_can_have_asymmetric_functional_effects():
    # B's two equally weighted items rely on different coordinates. A's unit
    # matters for half of B, although the two top-1 selections are disjoint.
    a, b = specs()[:2]
    b = replace(b, test=[*b.test, fo.Choice("5 1", "1", "3")])
    result = fit([a, b], top_k=1).validate(intervention="zero", metric="accuracy", n_random=0)
    pair = result.compare(task_selectivity=True)["pairs"][0]
    assert pair["intersection"] == 0
    effects = pair["task_selectivity"]["raw"]
    assert effects["a_to_b"] == 0.5
    assert effects["b_to_a"] == 0
    assert effects["a_preference"] == effects["b_preference"] == 0.5


def test_selectivity_requires_full_matrix_and_like_metrics():
    study = fit(top_k=1)
    transfer = study.validate(include_self=False, n_random=0)
    assert len(transfer.compare()["pairs"]) == 3
    with pytest.raises(ValueError, match="include_self=True"):
        transfer.compare(task_selectivity=True)
    a, b = specs()[:2]
    mixed = fit([replace(a, test=["0 1"]), b], top_k=1).validate(n_random=0)
    with pytest.raises(ValueError, match="same metric"):
        mixed.compare(task_selectivity=True)


@pytest.mark.parametrize("direction", ["drop", "change"])
def test_directed_matrix(direction):
    result = fit(top_k=1).validate(intervention="zero", n_random=3, direction=direction)
    matrix = result.matrix()
    adjusted = result.matrix(adjusted=True)
    assert set(matrix) == set(adjusted) == {"a", "b", "c"}
    for row in result.effects:
        a, b = row["network"], row["task"]
        assert matrix[a][b] == row[direction]
        assert adjusted[a][b] == (1 if direction == "drop" else -1) * row["excess_drop"]
    transfer = fit(top_k=1).validate(n_random=0, include_self=False)
    assert all(name not in row for name, row in transfer.matrix().items())
    with pytest.raises(ValueError, match="matched controls"):
        transfer.matrix(adjusted=True)
