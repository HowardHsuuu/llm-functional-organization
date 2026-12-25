"""Public entry points for localization, interventions and overlap."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from itertools import combinations, product
from pathlib import Path
from typing import Any

import torch

from ._inference import Corpora, check_names, collect, encode, inference, mean_logprob
from .behavior import Task, score_task
from .corpus import PreparedCorpus
from .interventions import Edit, evaluate_networks, validate
from .io import save_json
from .localization import METHODS, Calibration, Contrast, select
from .networks import Network, compare
from .pairs import Pairs, attribute, encode_pairs, fingerprint
from .presets import NetworkSpec
from .sites import modules

Scorer = Callable[[torch.nn.Module, Any], float]


def _contrasts(groups, contrasts, method):
    if len(groups) < 2:
        raise ValueError("Provide at least two corpus groups")
    if method not in METHODS:
        raise ValueError(f"Choose a method from {METHODS}. For attribution use localize_pairs().")
    if contrasts is None:
        contrasts = {k: Contrast(k, tuple(c for c in groups if k != c)) for k in groups}
    check_names(contrasts, "contrasts")
    result = {}
    for name, spec in contrasts.items():
        if isinstance(spec, (tuple, list)) and len(spec) == 2:
            spec = Contrast(*spec)
        if not isinstance(spec, Contrast) or not isinstance(spec.control, (str, tuple, list)):
            raise TypeError(f"Expected a Contrast or (target, control) for {name!r}")
        keys = (spec.target, *spec.controls)
        if (
            len(keys) < 2
            or not all(isinstance(k, str) and k in groups for k in keys)
            or len(set(keys)) != len(keys)
        ):
            raise ValueError(f"{name!r} needs distinct, known corpus groups")
        chosen = method if spec.method is None else spec.method
        if chosen not in METHODS:
            raise ValueError(f"Invalid method for {name!r}. Choose from {METHODS}")
        result[name] = replace(spec, method=chosen)
    return result


def _validate(model, site, top_k, batch_size, max_length):
    for name, value in (("batch_size", batch_size), ("top_k", top_k), ("max_length", max_length)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    modules(model, site)


def localize(
    model: torch.nn.Module,
    tokenizer,
    corpora: Corpora | None = None,
    *,
    top_k: int | None = None,
    networks: Sequence[str | NetworkSpec | PreparedCorpus] | None = None,
    fraction: float | None = None,
    positive_only: bool = False,
    pooling: str = "mean",
    normalize_attribution: bool = False,
    answer_only: bool = False,
    min_both_correct: float | None = None,
    aligned_only: bool = False,
    contrasts: Mapping[str, Contrast | tuple[str, str]] | None = None,
    method: str | None = None,
    site: str = "residual",
    batch_size: int = 4,
    max_length: int = 512,
) -> Study:
    """Rank residual coordinates or MLP neurons within one model.

    Supply at least two networks. For text contrasts, abs_t (default) compares
    absolute pooled responses and signed_t compares signed responses with a
    Welch t statistic. mean_diff ranks target minus control means, and dim
    ranks their absolute difference while retaining the sign in scores.
    Pool tokens by mean or last_token. For residuals, hidden_last_token uses
    model-reported hidden states for ranking and block outputs for edits.

    Pair-only inputs default to attribution at the last prompt token. A network's
    method overrides the study default. aligned_only keeps equal token lengths.
    min_both_correct filters for correct predictions on both prompts and requires
    at least the given success rate. answer_only excludes foil gradients.
    normalize_attribution divides by the mean clean minus corrupted score gap.

    Set top_k or fraction across all layers. positive_only can leave fewer than k
    units. For named text groups with optional contrasts, use corpora and top_k.
    Call study.overlap() for unit comparisons or study.validate() to test behavior.
    """
    if networks is not None:
        if corpora is not None or contrasts is not None:
            raise ValueError("Supply networks or corpora with contrasts, not both")
        from .design import fit_networks

        return fit_networks(
            model,
            tokenizer,
            networks,
            site=site,
            method=method,
            top_k=top_k,
            fraction=fraction,
            positive_only=positive_only,
            pooling=pooling,
            batch_size=batch_size,
            max_length=max_length,
            normalize=normalize_attribution,
            answer_only=answer_only,
            min_both_correct=min_both_correct,
            aligned_only=aligned_only,
        )
    if (
        fraction is not None
        or positive_only
        or normalize_attribution
        or answer_only
        or min_both_correct is not None
        or aligned_only
    ):
        raise ValueError("Use networks= for selection and attribution options")
    _validate(model, site, top_k, batch_size, max_length)
    check_names(corpora, "corpora")
    plan = _contrasts(corpora, contrasts, method if method is not None else "abs_t")
    used = {key for c in plan.values() for key in (c.target, *c.controls)}
    encoded = encode(
        tokenizer,
        {k: v for k, v in corpora.items() if k in used},
        batch_size=batch_size,
        max_length=max_length,
        held_out=False,
    )
    seen = set()
    for name, rows in encoded.items():
        for row in rows:
            key = fingerprint(row)
            if key in seen:
                raise ValueError(f"Duplicate token sequence in localizer group {name!r}")
            seen.add(key)
    for name, contrast in plan.items():
        if (
            contrast.method in ("signed_t", "abs_t")
            and min(len(encoded[contrast.target]), sum(len(encoded[k]) for k in contrast.controls))
            < 2
        ):
            raise ValueError(f"{name!r} needs at least two texts on each side for a t statistic")
    with inference(model):
        stats = {
            name: collect(model, tokenizer, rows, batch_size, site, pooling)
            for name, rows in encoded.items()
        }
    fitted = {name: select(stats, name, spec, top_k) for name, spec in plan.items()}
    return Study._from_fit(
        model, tokenizer, site, batch_size, max_length, fitted, encoded, seen, pooling
    )


def localize_pairs(
    model: torch.nn.Module,
    tokenizer,
    pairs: Pairs,
    *,
    top_k: int,
    site: str = "mlp",
    max_length: int = 512,
) -> Study:
    """Rank coordinates by first-order attribution on answer margins, one pair at a time."""
    _validate(model, site, top_k, 1, max_length)
    if torch.is_inference_mode_enabled():
        raise ValueError("Attribution needs gradients. Exit torch.inference_mode() first.")
    encoded, seen = encode_pairs(tokenizer, pairs, max_length)
    with inference(model):
        fitted = {name: attribute(model, site, rows, name, top_k) for name, rows in encoded.items()}
    return Study._from_fit(
        model, tokenizer, site, 1, max_length, fitted, encoded, seen, "last_prompt"
    )


@dataclass(eq=False)
class Study:
    """Networks localized on one model at a common activation site."""

    model: torch.nn.Module = field(repr=False)
    tokenizer: Any = field(repr=False)
    site: str
    batch_size: int
    max_length: int
    networks: dict[str, Network]
    group_sizes: dict[str, int | dict[str, int]]
    pooling: str
    _calibration: dict[str, Calibration] = field(repr=False)
    _seen: set[bytes] = field(repr=False)
    _specs: dict = field(default_factory=dict, repr=False)
    settings: dict = field(default_factory=dict)
    _by_network: dict = field(default_factory=dict, repr=False)
    _development: set[bytes] = field(default_factory=set, repr=False)
    _selection_reference: Sequence[str] | None = field(default=None, repr=False)

    def validate(self, tests=None, **options):
        """Intervene on each network across tasks, with layer-matched random controls.

        Pass tests by network name or use the attached test items. For choices and
        prompt pairs, metric="auto" scores the mean margin in nats. Use "accuracy"
        for the fraction with positive margins. For pairs with foils, "both_correct"
        tests both prompts and "normalized_margin" scales by the clean-corrupted
        gap. Answers use summed log probability, or per-token means with
        normalization="mean". Plain texts use token-weighted "mean_logprob".

        intervention="mean" replaces units with localizer means or means from
        reference texts. "zero" removes activations. "steer" adds alpha times
        the mean target minus control (or clean minus corrupted) activation.
        These edit all positions by default. "patch" copies corrupted activations
        into clean prompts. "restore" reverses this and scores the clean answer
        on the corrupted prompt. Both default to position="last_prompt".
        Use "all" with aligned pairs. For transfer alone, use include_self=False.

        Effects default to baseline minus edited score (direction="drop"), or
        edited minus baseline ("change") for restore and steer. n_random=5 draws
        layer-matched controls per network. After select_k, validation inherits
        development settings with a fresh control seed unless overridden.
        """
        from .validation import validate_study

        return validate_study(self, tests, **options)

    @property
    def sizes(self) -> dict[str, int]:
        """Report the actual number of selected units in each network."""
        return {name: len(net.units) for name, net in self.networks.items()}

    def select_k(self, development=None, *, candidates, min_effect, **options):
        """Select the smallest tested size meeting both raw and adjusted effect thresholds.

        Use attached development items or provide them by network name. Set min_effect
        to a positive number or a mapping keyed by network. Use the same intervention
        options as validate(). NoEligibleSize carries the missing names and curves.
        """
        from .selection import select_k

        return select_k(self, development, candidates, min_effect, **options)

    def at_k(self, k):
        """Reuse the fit with a smaller integer or a mapping of network names to budgets."""
        if isinstance(k, Mapping) and set(k) != set(self.networks):
            raise ValueError("Provide a size for every network")
        networks = {}
        for name, net in self.networks.items():
            size = k[name] if isinstance(k, Mapping) else k
            if type(size) is not int or not 1 <= size <= len(net.units):
                raise ValueError(f"Invalid size for {name!r}. Localize with a larger top_k first.")
            networks[name] = replace(net, units=net.units[:size], scores=net.scores[:size])
        settings = {k: v for k, v in self.settings.items() if k != "selection"}
        return replace(self, networks=networks, settings=settings, _selection_reference=None)

    @classmethod
    def _from_fit(
        cls, model, tokenizer, site, batch_size, max_length, fitted, encoded, seen, pooling
    ):
        return cls(
            model,
            tokenizer,
            site,
            batch_size,
            max_length,
            {k: net for k, (net, _) in fitted.items()},
            {k: len(rows) for k, rows in encoded.items()},
            pooling,
            {k: cal for k, (_, cal) in fitted.items()},
            seen,
        )

    @property
    def width(self) -> int:
        return next(iter(self._calibration.values())).mean.shape[1]

    def overlap(self, other: Study | None = None) -> list[dict]:
        """Compare within this study or across studies sharing a model and site."""
        if other is None:
            pairs = combinations(self.networks.values(), 2)
        else:
            if (
                self.model is not other.model
                or self.site != other.site
                or self.width != other.width
            ):
                raise ValueError("Network comparisons require the same model and activation site")
            pairs = product(self.networks.values(), other.networks.values())
        return [compare(a, b, self.width) for a, b in pairs]

    @contextmanager
    def intervene(self, name: str, intervention: str = "mean", *, alpha: float = 1.0):
        """Edit every token temporarily for custom downstream work."""
        validate(intervention, alpha)
        edit = Edit(intervention, self.networks[name].units, self._calibration[name], alpha)
        with inference(self.model), edit.apply(self.model, self.site):
            yield self.model

    def evaluate(self, held_out: Corpora, *, intervention="mean", alpha=1.0, n_random=5, seed=0):
        """Measure the change in token-weighted next-token log probability."""
        rows = encode(
            self.tokenizer,
            held_out,
            batch_size=self.batch_size,
            max_length=self.max_length,
            held_out=True,
        )
        for name, group in rows.items():
            if any(fingerprint(row) in self._seen for row in group):
                raise ValueError(
                    f"Held-out group {name!r} overlaps the localizer or development split"
                )
        tasks = {
            name: partial(mean_logprob, rows=group, batch_size=self.batch_size)
            for name, group in rows.items()
        }
        results = self.evaluate_tasks(
            tasks, intervention=intervention, alpha=alpha, n_random=n_random, seed=seed
        )
        for row in results:
            group = rows[row["task"]]
            row.update(
                metric="mean_logprob",
                n_texts=len(group),
                n_predictions=sum(len(ids) - 1 for ids in group),
            )
        return results

    def evaluate_tasks(
        self, tasks: Mapping[str, Scorer], *, intervention="mean", alpha=1.0, n_random=5, seed=0
    ):
        """Run deterministic higher-is-better callbacks under each intervention."""
        check_names(tasks, "tasks")

        def score(edit):
            with nullcontext() if edit is None else edit.apply(self.model, self.site):
                return {name: float(fn(self.model, self.tokenizer)) for name, fn in tasks.items()}

        with inference(self.model):
            return evaluate_networks(self, score, intervention, alpha, n_random, seed)

    def evaluate_pairs(
        self,
        held_out: Pairs,
        *,
        intervention="patch",
        position="last_prompt",
        alpha=1.0,
        n_random=5,
        seed=0,
    ):
        """Edit the final prompt token or all aligned positions and score the answer margin."""
        if position not in ("last_prompt", "all"):
            raise ValueError("position must be 'last_prompt' or 'all'")
        rows, _ = encode_pairs(self.tokenizer, held_out, self.max_length, seen=self._seen)
        if position == "all" and intervention in ("patch", "restore"):
            for name, group in rows.items():
                if any(len(row.clean) != len(row.corrupted) for row in group):
                    raise ValueError(
                        f"All-position patching needs aligned prompt lengths in {name!r}"
                    )
        if any(row.foil is None for group in rows.values() for row in group):
            raise ValueError("evaluate_pairs requires a foil. Use validate for shared answers.")
        tasks = {name: Task("pair", group, set(), "margin", 0.5) for name, group in rows.items()}

        def score(edit):
            return {
                name: score_task(self, task, edit, position, intervention == "restore", False)[0]
                for name, task in tasks.items()
            }

        with inference(self.model):
            results = evaluate_networks(
                self, score, intervention, alpha, n_random, seed, position=position
            )
        for row in results:
            row.update(
                n_pairs=len(rows[row["task"]]),
                recipient="corrupted" if intervention == "restore" else "clean",
            )
        return results

    def save(self, path: str | Path, *, effects: list[dict] | None = None) -> Path:
        """Export a JSON report without raw texts, model weights or cached activations."""
        return save_json({**self._report(effects), "overlap": self.overlap()}, path)

    def _report(self, effects):
        from . import __version__

        return {
            "funcorg_version": __version__,
            "model_type": type(self.model).__name__,
            "tokenizer_type": type(self.tokenizer).__name__,
            "site": self.site,
            "pooling": self.pooling,
            "width": self.width,
            "n_layers": len(modules(self.model, self.site)),
            "group_sizes": self.group_sizes,
            "settings": self.settings,
            "batch_size": self.batch_size,
            "max_length": self.max_length,
            "networks": {
                name: {**asdict(net), "layer_counts": net.layer_counts}
                for name, net in self.networks.items()
            },
            "effects": effects if effects is not None else [],
        }
