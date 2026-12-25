"""Pairwise structure, directed intervention effects and optional geometry."""

from math import log

import numpy as np

from ._inference import activations, encode, inference
from .pairs import fingerprint


def profile(net, n_layers):
    counts = net.layer_counts
    peak = max(counts, key=counts.get)
    k = len(net.units)
    fractions = [count / k for count in counts.values()]
    return {
        "size": k,
        "layer_counts": {str(i): n for i, n in counts.items()},
        "layers_touched": len(counts),
        "peak_layer": peak,
        "peak_fraction": counts[peak] / k,
        "mean_layer": sum(i * n for i, n in counts.items()) / k,
        "layer_entropy": -sum(p * log(p) for p in fractions) / log(max(2, n_layers)),
    }


def _cka(a, b):
    if len(a) != len(b) or len(a) < 3:
        raise ValueError("CKA needs at least three aligned rows per network with equal counts")
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    a -= a.mean(axis=0)
    b -= b.mean(axis=0)
    x, y = a @ a.T, b @ b.T
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.sum(x * y) / denom) if denom > 0 else None


def _ranks(x):
    _, index, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - 0.5 * (counts - 1))[index]


def _rsa(groups):
    """Spearman correlation of Pearson distances with between-group membership."""
    x = np.concatenate(list(groups.values())).astype(np.float64)
    labels = np.repeat(np.arange(len(groups)), [len(rows) for rows in groups.values()])
    x -= x.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms == 0):
        return None
    x /= norms
    i, j = np.triu_indices(len(x), k=1)
    dist = 1 - (x @ x.T)[i, j].clip(-1, 1)
    split = labels[i] != labels[j]
    if not split.any() or split.all():
        return None
    ranks = _ranks(dist)
    return {
        "rsa_spearman": float(np.corrcoef(ranks, split)[0, 1]) if ranks.std() else None,
        "within_mean_distance": float(dist[~split].mean()),
        "between_mean_distance": float(dist[split].mean()),
    }


def _geometry(study, analysis, pairs, aligned):
    if set(analysis) != set(study.networks):
        raise ValueError("Analysis names must match the localized networks")
    groups = encode(
        study.tokenizer,
        analysis,
        batch_size=study.batch_size,
        max_length=study.max_length,
        held_out=False,
    )
    if aligned and (
        len({len(rows) for rows in groups.values()}) != 1 or min(map(len, groups.values())) < 3
    ):
        raise ValueError("CKA needs at least three aligned rows per network with equal counts")
    for name, rows in groups.items():
        if any(fingerprint(row) in study._seen for row in rows):
            raise ValueError(
                f"Analysis stimuli for {name!r} overlap localization or k selection. "
                "Use independent analysis texts."
            )
    pooling = "last_token" if study.pooling == "last_prompt" else study.pooling
    arrays = {}
    with inference(study.model):
        for key, rows in groups.items():
            batches = activations(
                study.model, study.tokenizer, rows, study.batch_size, study.site, pooling
            )
            arrays[key] = np.concatenate([values for values, _ in batches])

    def selected(name, units):
        layers, dims = zip(*sorted(units), strict=True)
        return arrays[name][:, layers, dims]

    unit_sets = {k: set(net.units) for k, net in study.networks.items()}
    union = set.union(*unit_sets.values())
    for row in pairs:
        a, b = row["a"], row["b"]
        shared_space = unit_sets[a] | unit_sets[b]
        x, y = selected(a, shared_space), selected(b, shared_space)
        row["union_rsa"] = _rsa({a: x, b: y})
        if aligned:
            row["union_cka"] = _cka(x, y)
            row["layerwise_cka"] = [
                _cka(arrays[a][:, i], arrays[b][:, i]) for i in range(arrays[a].shape[1])
            ]
            row["last_layer_cka"] = row["layerwise_cka"][-1]
    return {
        "aligned": aligned,
        "pooling": pooling,
        "sizes": {k: len(v) for k, v in groups.items()},
        "last_layer_rsa": _rsa({k: data[:, -1] for k, data in arrays.items()}),
        "union_rsa": _rsa({k: selected(k, union) for k in groups}),
    }


def _domain_stats(pairs, labels, permutations, seed):
    if not labels or any(v is None for v in labels.values()):
        if permutations:
            raise ValueError("Supply a domain label on every NetworkSpec for permutation tests")
        return None
    idx = {k: i for i, k in enumerate(labels)}
    left = np.array([idx[row["a"]] for row in pairs])
    right = np.array([idx[row["b"]] for row in pairs])
    domains = np.array(list(labels.values()))
    same = domains[left] == domains[right]
    if same.all() or not same.any():
        if permutations:
            raise ValueError(
                "Need both within-domain and cross-domain pairs for a permutation test"
            )
        return None
    # One label permutation per task. Averaging both directions per pair gives
    # the same group mean as pooling the complete off-diagonal directed matrix.
    comparable = len({r[key] for r in pairs for key in ("metric_a", "metric_b")}) == 1
    values = np.array([[row["jaccard"], (row["a_to_b"] + row["b_to_a"]) / 2] for row in pairs])
    if not comparable:
        values = values[:, :1]
    within, across = values[same].mean(0), values[~same].mean(0)
    observed = within - across
    hits = np.zeros(values.shape[1], dtype=int)
    rng = np.random.default_rng(seed)
    for _ in range(permutations):
        shuffled = rng.permutation(domains)
        mask = shuffled[left] == shuffled[right]
        hits += values[mask].mean(0) - values[~mask].mean(0) >= observed
    result = {
        name: {
            "within": float(within[i]),
            "across": float(across[i]),
            "difference": float(observed[i]),
            "n_within_pairs": int(same.sum()),
            "n_across_pairs": int((~same).sum()),
            "p_greater": float((hits[i] + 1) / (permutations + 1)) if permutations else None,
        }
        for i, name in enumerate(["jaccard", "effect"][: values.shape[1]])
    }
    result.setdefault("effect", None)
    return result


def _contrasts(aa, ab, ba, bb):
    """Keep both within-network contrasts visible even when the sum is large."""
    a_preference = aa - ab
    b_preference = bb - ba
    return {
        "a_to_a": aa,
        "a_to_b": ab,
        "b_to_a": ba,
        "b_to_b": bb,
        "a_preference": a_preference,
        "b_preference": b_preference,
        "interaction": a_preference + b_preference,
    }


def _task_selectivity(effects, a, b, direction):
    """Compare two edits on the same held-out tasks, retaining the diagonal."""
    cells = [effects.get(key) for key in [(a, a), (a, b), (b, a), (b, b)]]
    if any(cell is None for cell in cells):
        raise ValueError("Task selectivity needs held-out tests with include_self=True")
    if len({cell["metric"] for cell in cells}) != 1:
        raise ValueError("Task selectivity requires comparable scores with the same metric")
    sign = 1 if direction == "drop" else -1
    adjusted = None
    if all(cell["excess_drop"] is not None for cell in cells):
        adjusted = _contrasts(*(sign * cell["excess_drop"] for cell in cells))
    return {
        "metric": cells[0]["metric"],
        "direction": direction,
        "raw": _contrasts(*(cell[direction] for cell in cells)),
        "adjusted": adjusted,
    }


def compare_results(validation, *, analysis, aligned, permutations, seed, task_selectivity=False):
    if type(permutations) is not int or permutations < 0:
        raise ValueError("permutations must be a nonnegative integer")
    study = validation.study
    direction = validation.settings["direction"]
    effects = {(r["network"], r["task"]): r for r in validation.effects}
    profiles = {
        k: profile(net, study._calibration[k].mean.shape[0]) for k, net in study.networks.items()
    }
    pairs = study.overlap()
    for row in pairs:
        a, b = row["a"], row["b"]
        if task_selectivity:
            row["task_selectivity"] = _task_selectivity(effects, a, b, direction)
        row.update(
            peak_layer_gap=abs(profiles[a]["peak_layer"] - profiles[b]["peak_layer"]),
            mean_layer_gap=abs(profiles[a]["mean_layer"] - profiles[b]["mean_layer"]),
            a_to_b=effects[a, b][direction],
            b_to_a=effects[b, a][direction],
            metric_a=effects[b, a]["metric"],
            metric_b=effects[a, b]["metric"],
        )
    if analysis is False:
        analysis = None
    if analysis is True:
        analysis = {k: spec.analysis for k, spec in study._specs.items()}
        missing = [name for name in study.networks if not analysis.get(name)]
        if missing:
            raise ValueError(
                f"Supply analysis texts for {missing} or pass compare(analysis=...) with a mapping."
            )
    if aligned and not analysis:
        raise ValueError("Supply aligned analysis stimuli for CKA")
    geometry = _geometry(study, analysis, pairs, aligned) if analysis is not None else None
    labels = study.settings.get("domains", {})
    return {
        "pairs": pairs,
        "profiles": profiles,
        "domains": labels,
        "direction": direction,
        "geometry": geometry,
        "domain_stats": _domain_stats(pairs, labels, permutations, seed),
        "permutations": permutations,
        "seed": seed,
    }
