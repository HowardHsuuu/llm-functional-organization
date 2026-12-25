"""Optional analyses on completed pairwise reports. Install funcorg[stats]."""

from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import kendalltau

from ._inference import check_names


def _ari(labels, clusters):
    def pairs(counts):
        return (counts * (counts - 1)).sum() / 2

    _, a = np.unique(labels, return_inverse=True)
    _, b = np.unique(clusters, return_inverse=True)
    common = pairs(np.bincount(a * (b.max() + 1) + b))
    same_a, same_b = pairs(np.bincount(a)), pairs(np.bincount(b))
    expected = same_a * same_b / (len(a) * (len(a) - 1) / 2)
    maximum = (same_a + same_b) / 2
    return float((common - expected) / (maximum - expected)) if maximum != expected else 1.0


def cluster_overlap(comparison, domains, *, neighbors=5, permutations=0, seed=42):
    """Average-linkage clustering of a symmetrized nearest-neighbor Jaccard graph."""
    check_names(domains, "domains")
    names = list(domains)
    n = len(names)
    if n < 3 or type(neighbors) is not int or neighbors < 1:
        raise ValueError("Supply at least three names and a positive neighbor count")
    if type(permutations) is not int or permutations < 0:
        raise ValueError("permutations must be a nonnegative integer")
    labels = np.array(list(domains.values()))
    if not 1 < len(set(labels)) < n:
        raise ValueError("Need at least two domains and one within-domain pair")
    edges = {frozenset((r["a"], r["b"])): r["jaccard"] for r in comparison["pairs"]}
    matrix = np.zeros((n, n))
    for i, j in combinations(range(n), 2):
        pair = frozenset((names[i], names[j]))
        if pair not in edges:
            raise ValueError("All requested task pairs must be present")
        matrix[i, j] = matrix[j, i] = edges[pair]
    graph = np.zeros_like(matrix)
    for i in range(n):
        keep = np.argsort(matrix[i])[::-1][:neighbors]
        graph[i, keep] = matrix[i, keep]
    distance = 1 - np.maximum(graph, graph.T)
    np.fill_diagonal(distance, 0)
    tree = linkage(squareform(distance), method="average")
    predicted = fcluster(tree, t=len(set(labels)), criterion="maxclust")
    observed = _ari(labels, predicted)
    rng = np.random.default_rng(seed)
    hits = sum(_ari(rng.permutation(labels), predicted) >= observed for _ in range(permutations))
    return {
        "clusters": dict(zip(names, map(int, predicted), strict=True)),
        "ari": observed,
        "p_greater": (hits + 1) / (permutations + 1) if permutations else None,
    }


def compare_models(comparisons, *, metric="jaccard"):
    """Aggregate available task pairs and correlate common pairs with Kendall tau-b."""
    check_names(comparisons, "comparisons")
    if metric not in ("jaccard", "dice", "effect"):
        raise ValueError("Choose jaccard, dice or effect")
    values = defaultdict(list)
    models = {}
    measures = set()
    for name, result in comparisons.items():
        scores = {}
        for row in result["pairs"]:
            a, b = row["a"], row["b"]
            if metric == "effect":
                measures.update(
                    [(result["direction"], row["metric_a"]), (result["direction"], row["metric_b"])]
                )
                scores[a, b] = row["a_to_b"]
                scores[b, a] = row["b_to_a"]
            else:
                scores[tuple(sorted([a, b]))] = row[metric]
        models[name] = scores
        for key, value in scores.items():
            values[key].append(value)
    if len(measures) > 1:
        raise ValueError("Compare effects measured with the same direction and metric")
    means = [
        {"a": a, "b": b, "mean": float(np.mean(x)), "n_models": len(x)}
        for (a, b), x in values.items()
    ]
    agreement = []
    for a, b in combinations(models, 2):
        common = sorted(models[a].keys() & models[b].keys())
        x, y = ([models[m][k] for k in common] for m in (a, b))
        tau = float(kendalltau(x, y).statistic) if len(set(x)) > 1 and len(set(y)) > 1 else None
        agreement.append({"a": a, "b": b, "n_common": len(common), "kendall_tau": tau})
    return {"metric": metric, "pairs": means, "agreement": agreement}
