"""Choose network sizes on a separate behavioral development split."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from math import isclose, isfinite

from ._inference import check_names
from .corpus import _prompts
from .validation import _evaluate_study


class NoEligibleSize(ValueError):
    """No threshold crossing for at least one network. Inspect the development curves."""

    def __init__(self, missing, curves):
        self.missing = tuple(missing)
        self.curves = curves
        super().__init__(f"No candidate reached min_effect for {missing}. No sizes selected.")


def select_k(study, development, candidates, min_effect, **options):
    """Scan a common grid and retain the first on-task threshold crossing per network."""
    if development is None:
        development = {name: spec.development for name, spec in study._specs.items()}
    if isinstance(development, Mapping):
        missing = [name for name in study.networks if not development.get(name)]
        if missing:
            raise ValueError(
                f"Missing development items for {missing}. Reserve dev_fraction on a pool "
                "or pass a mapping of network names to development items."
            )
    check_names(development, "development")
    if any(
        not isinstance(items, Sequence) or isinstance(items, str) for items in development.values()
    ):
        raise ValueError("Supply a sequence of development items for each network")
    final_prompts = {
        prompt for spec in study._specs.values() for item in spec.test for prompt in _prompts(item)
    }
    if any(
        prompt in final_prompts
        for items in development.values()
        for item in items
        for prompt in _prompts(item)
    ):
        raise ValueError("Development data overlaps a reserved final test. Use independent items.")
    grid = list(candidates)
    if not grid or any(type(k) is not int or k <= 0 for k in grid):
        raise ValueError("candidates must contain positive integer sizes")
    grid = sorted(set(grid))
    names = list(study.networks)
    if len(grid) < 2:
        raise ValueError("Use at least two candidate sizes or set a fixed top_k")
    if any(len(net.units) < grid[-1] for net in study.networks.values()):
        raise ValueError("Localize at least as many units as the largest candidate for every task")
    common_threshold = not isinstance(min_effect, Mapping)
    if common_threshold:
        min_effect = dict.fromkeys(names, min_effect)
    if set(min_effect) != set(names) or any(
        type(x) not in (float, int) or not isfinite(x) or x <= 0 for x in min_effect.values()
    ):
        raise ValueError("min_effect must give a positive finite threshold for every network")
    if options.get("n_random", 5) == 0:
        raise ValueError("Adaptive selection needs at least one layer-matched random control")
    # Low-level evaluation also defaults to zero. Keep development draws separate.
    options.setdefault("seed", 42)
    curves = {name: [] for name in names}
    selected = {}
    for k in grid:
        rows, settings, keys = _evaluate_study(
            study.at_k(k), development, self_only=True, **options
        )
        if common_threshold and len({row["metric"] for row in rows}) > 1:
            raise ValueError("Use per-network min_effect thresholds for different metrics")
        for row in rows:
            name = row["network"]
            sign = 1 if settings["direction"] == "drop" else -1
            effect = sign * row["drop"]
            control = sign * row["random_mean_drop"]
            excess = effect - control
            curves[name].append(
                {
                    "k": k,
                    "metric": row["metric"],
                    "n_items": row["n_items"],
                    "effect": effect,
                    "random_mean": control,
                    "excess": excess,
                }
            )
            # Requiring an absolute effect too prevents selecting an inactive
            # network merely because editing random units improved performance.
            score = min(effect, excess)
            if score >= min_effect[name] or isclose(score, min_effect[name], rel_tol=1e-12):
                selected.setdefault(name, k)
    missing = [name for name in names if name not in selected]
    if missing:
        raise NoEligibleSize(missing, curves)
    chosen = study.at_k(selected)
    selection = {
        "rule": "smallest_effect_over_controls",
        "min_effect": dict(min_effect),
        "selected_k": selected,
        "curves": curves,
        "development": settings,
    }
    return replace(
        chosen,
        settings={**chosen.settings, "selection": selection},
        _selection_reference=options.get("reference"),
        _development=study._development | keys,
        _seen=study._seen | keys,
    )
