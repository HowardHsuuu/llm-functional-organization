"""Directed source-by-task validation, followed by unordered network comparisons."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from ._inference import check_names, collect, encode, inference
from .behavior import prepare, score_task
from .interventions import Edit, control_rng, effect_row, sample_like, validate
from .io import save_json
from .organization import compare_results
from .pairs import fingerprint


@dataclass
class Validation:
    """A record of the causal tests for one fitted study and one intervention."""

    study: object = field(repr=False)
    effects: list[dict] = field(repr=False)
    settings: dict

    @property
    def specificity(self):
        """Within-domain versus across-domain effects, excluding all self tests."""
        stats = self.compare()["domain_stats"]
        return stats["effect"] if stats else None

    def matrix(self, *, adjusted=False) -> dict[str, dict[str, float]]:
        """Return effects indexed by edited network and task, respecting the scoring direction."""
        direction = self.settings["direction"]
        result = {}
        for row in self.effects:
            value = row[direction]
            if adjusted:
                if row["excess_drop"] is None:
                    raise ValueError("Adjusted effects need matched controls. Use n_random > 0.")
                value = row["excess_drop"] if direction == "drop" else -row["excess_drop"]
            result.setdefault(row["network"], {})[row["task"]] = value
        return result

    def compare(
        self, *, analysis=None, aligned=False, permutations=0, seed=42, task_selectivity=False
    ):
        """Compare unit overlap, directed effects and optional task selectivity.

        Set task_selectivity=True for own minus other effects on comparable tasks.
        Pass analysis=True for the attached texts or a mapping by network for RSA.
        Pairwise RSA uses the union of the pair's units. Add aligned=True for
        CKA only with at least three matched items in corresponding order.
        Set permutations > 0 to test within minus across-domain means for Jaccard
        overlap and raw cross-task effects, excluding the diagonal.
        """
        return compare_results(
            self,
            analysis=analysis,
            aligned=aligned,
            permutations=permutations,
            seed=seed,
            task_selectivity=task_selectivity,
        )

    def save(self, path, **compare_options):
        """Save the network definitions, validation results and comparisons together."""
        comparison = self.compare(**compare_options)
        return save_json(
            {
                **self.study._report(self.effects),
                "validation": self.settings,
                "comparison": comparison,
            },
            path,
        )


def _calibrations(study, texts, tasks):
    if texts is None:
        return study._calibration, set()
    groups = encode(
        study.tokenizer,
        {"reference": texts},
        batch_size=study.batch_size,
        max_length=study.max_length,
        held_out=False,
    )
    pooled = "last_token" if study.pooling == "last_prompt" else study.pooling
    test_keys = set().union(*(t.keys for t in tasks.values()))
    reference_keys = {fingerprint(r) for r in groups["reference"]}
    if reference_keys & test_keys:
        raise ValueError("Reference texts overlap the behavioral test prompts")
    common = collect(
        study.model, study.tokenizer, groups["reference"], study.batch_size, study.site, pooled
    )
    values = {k: replace(cal, mean=common.edit_mean) for k, cal in study._calibration.items()}
    return values, reference_keys


def _evaluate_study(
    study,
    tests=None,
    *,
    intervention="mean",
    metric="auto",
    position=None,
    normalization="sum",
    alpha=1.0,
    n_random=5,
    seed=0,
    include_self=True,
    reference=None,
    direction=None,
    self_only=False,
):
    """Test all directed effects using a common metric, or auto-select per task."""
    names = list(study.networks)
    if len(names) < 2:
        raise ValueError("For a single network, use evaluate, evaluate_tasks or evaluate_pairs")
    if self_only and not include_self:
        raise ValueError("Adaptive selection needs on-task development items")
    reuse_pairs = isinstance(tests, str) and tests == "localizer_pairs"
    if reuse_pairs:
        if include_self:
            raise ValueError("Reusing localizer pairs requires include_self=False")
        if not study._specs or any(net.method != "attribution" for net in study.networks.values()):
            raise ValueError("Reusing pairs requires attribution via networks= for every task")
        tests = {name: spec.pairs for name, spec in study._specs.items()}
    elif tests is None:
        tests = {name: spec.test for name, spec in study._specs.items()}
        missing = [name for name in names if not tests.get(name)]
        if missing:
            raise ValueError(
                f"Supply held-out test items for {missing} in NetworkSpec or validate(tests=...)."
            )
    check_names(tests, "tests")
    if set(tests) != set(names):
        raise ValueError("Test names must match the localized networks")
    if position is None:
        position = "last_prompt" if intervention in ("patch", "restore") else "all"
    if position not in ("all", "last_prompt") or normalization not in ("sum", "mean"):
        raise ValueError("Use position='all' or 'last_prompt' and normalization='sum' or 'mean'")
    if reference is not None and intervention != "mean":
        raise ValueError("Reference texts only apply to mean replacement")
    if metric == "both_correct" and intervention == "restore":
        raise ValueError("Use patch for both_correct, which edits both directions")
    if direction is None:
        direction = "change" if intervention in ("restore", "steer") else "drop"
    if direction not in ("drop", "change"):
        raise ValueError("direction must be 'drop' or 'change'")
    validate(intervention, alpha, paired=True)
    rng = control_rng(n_random, seed)
    tasks = {
        name: prepare(study, name, tests[name], metric, intervention, position) for name in names
    }
    selection = study.settings.get("selection")
    for name, task in tasks.items():
        if (
            selection
            and metric == "auto"
            and intervention == selection["development"]["intervention"]
        ):
            selected_metric = selection["curves"][name][0]["metric"]
            if task.metric != selected_metric:
                raise ValueError(
                    f"Selected k for {name!r} using {selected_metric}, but test items imply "
                    f"{task.metric}. Match development items or specify the test metric explicitly."
                )
        forbidden = study._seen
        if not include_self and study._by_network:
            forbidden = set().union(*(study._by_network[k] for k in names if k != name))
        if task.keys & study._development:
            raise ValueError(
                f"Test {name!r} overlaps development or reference data used to select k"
            )
        if task.keys & forbidden:
            raise ValueError(f"Test {name!r} overlaps a localizer used to intervene on it")
    restore = intervention == "restore"
    average = normalization == "mean"
    effects = []
    with inference(study.model):
        calibrations, reference_keys = _calibrations(study, reference, tasks)
        baseline = {
            name: score_task(study, task, None, position, restore, average)
            for name, task in tasks.items()
        }
        counterparts = {
            name: score_task(study, task, None, position, not restore, average)[0]
            for name, task in tasks.items()
            if task.metric == "normalized_margin"
        }
        for name, net in study.networks.items():
            edits = [Edit(intervention, net.units, calibrations[name], alpha)]
            edits.extend(
                Edit(intervention, sample_like(net, study.width, rng), calibrations[name], alpha)
                for _ in range(n_random)
            )
            targets = (name,) if self_only else tasks
            for task_name in targets:
                if not include_self and task_name == name:
                    continue
                task = tasks[task_name]
                original, acc = baseline[task_name]
                scores = [
                    score_task(study, task, edit, position, restore, average) for edit in edits
                ]
                values = [s[0] for s in scores]
                if task.metric == "normalized_margin":
                    other = counterparts[task_name]
                    clean, corrupted = (other, original) if restore else (original, other)
                    gap = clean - corrupted
                    if abs(gap) < 1e-10:
                        raise ValueError(f"Cannot normalize zero baseline gap for {task_name!r}")
                    original = (original - corrupted) / gap
                    values = [(x - corrupted) / gap for x in values]
                if not np.isfinite([original, *values]).all():
                    raise ValueError(f"Non-finite scores for {task_name!r}")
                row = effect_row(
                    net,
                    study.site,
                    task_name,
                    task.metric,
                    intervention,
                    alpha,
                    position,
                    original,
                    values[0],
                    values[1:],
                    seed,
                )
                row.update(
                    n_items=len(task.rows),
                    task_kind=task.kind,
                    baseline_accuracy=acc,
                    chance=task.chance,
                    intervened_accuracy=scores[0][1],
                    accuracy_drop=None if acc is None else acc - scores[0][1],
                )
                effects.append(row)
    settings = {
        "intervention": intervention,
        "alpha": float(alpha) if intervention == "steer" else None,
        "position": position,
        "normalization": normalization,
        "include_self": include_self,
        "reuse_localizer_pairs": reuse_pairs,
        "direction": direction,
        "metric": metric,
        "seed": seed,
        "n_random": n_random,
        "reference_size": len(reference) if reference is not None else None,
    }
    # Both calibration and scoring inputs influence the development curve.
    return effects, settings, reference_keys.union(*(task.keys for task in tasks.values()))


def validate_study(study, tests=None, **options):
    """Evaluate all directed pairs with optional on-task controls."""
    selection = study.settings.get("selection")
    if selection:
        dev = selection["development"]
        options.setdefault("seed", (dev["seed"] + 1) % 2**32)
        if options.setdefault("intervention", dev["intervention"]) == dev["intervention"]:
            for name in ("position", "direction", "normalization", "metric", "n_random", "alpha"):
                if dev[name] is not None:
                    options.setdefault(name, dev[name])
            options.setdefault("reference", study._selection_reference)
    effects, settings, _ = _evaluate_study(study, tests, self_only=False, **options)
    return Validation(study, effects, settings)
