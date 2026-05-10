from __future__ import annotations

import numpy as np


def sparse_graph(w: np.ndarray, threshold_percentile: float = 95):
    import networkx as nx

    weights = np.abs(w.copy())
    np.fill_diagonal(weights, 0.0)
    upper = weights[np.triu_indices_from(weights, k=1)]
    threshold = float(np.percentile(upper, threshold_percentile))
    graph = nx.Graph()
    graph.add_nodes_from(range(w.shape[0]))
    for i in range(w.shape[0]):
        for j in range(i + 1, w.shape[0]):
            if weights[i, j] >= threshold:
                graph.add_edge(i, j, weight=float(weights[i, j]))
    return graph, threshold


def _nmi(a: list[int], b: list[int]) -> float:
    from collections import Counter
    import math

    n = len(a)
    joint = Counter(zip(a, b))
    ca = Counter(a)
    cb = Counter(b)
    mi = 0.0
    for (x, y), count in joint.items():
        pxy = count / n
        px = ca[x] / n
        py = cb[y] / n
        mi += pxy * math.log(pxy / (px * py))
    ha = -sum((count / n) * math.log(count / n) for count in ca.values())
    hb = -sum((count / n) * math.log(count / n) for count in cb.values())
    return float(2 * mi / (ha + hb)) if ha + hb else 0.0


def modularity(graph, labels: list[tuple[str, int]]) -> dict:
    import networkx as nx

    try:
        import community as community_louvain
        partition = community_louvain.best_partition(graph)
    except ImportError:
        communities = nx.community.greedy_modularity_communities(graph)
        partition = {node: idx for idx, community in enumerate(communities) for node in community}
    communities_by_id = {}
    for node, community in partition.items():
        communities_by_id.setdefault(community, set()).add(node)
    categories = sorted({label[0] for label in labels})
    task_ids = [categories.index(label[0]) for label in labels]
    community_ids = [partition.get(i, -1) for i in range(len(labels))]
    return {
        "modularity_Q": float(nx.community.modularity(graph, list(communities_by_id.values()))),
        "n_communities": len(communities_by_id),
        "community_sizes": {str(k): len(v) for k, v in communities_by_id.items()},
        "nmi_with_task_labels": _nmi(community_ids, task_ids),
    }


def small_world(graph, n_random: int = 100, seed: int = 42) -> dict:
    import networkx as nx

    if graph.number_of_nodes() < 10 or graph.number_of_edges() == 0:
        return {"sigma": None, "reason": "graph_too_small"}
    if not nx.is_connected(graph):
        component = max(nx.connected_components(graph), key=len)
        graph = graph.subgraph(component).copy()
    c = nx.average_clustering(graph)
    path_length = nx.average_shortest_path_length(graph)
    rng = np.random.RandomState(seed)
    cr, lr = [], []
    for _ in range(n_random):
        random_graph = nx.gnm_random_graph(
            graph.number_of_nodes(),
            graph.number_of_edges(),
            seed=int(rng.randint(0, 1e8)),
        )
        if nx.is_connected(random_graph):
            cr.append(nx.average_clustering(random_graph))
            lr.append(nx.average_shortest_path_length(random_graph))
    if not cr:
        return {"sigma": None, "reason": "random_graphs_disconnected"}
    gamma = c / (float(np.mean(cr)) + 1e-10)
    lam = path_length / (float(np.mean(lr)) + 1e-10)
    sigma = gamma / (lam + 1e-10)
    return {
        "C": float(c),
        "L": float(path_length),
        "C_rand": float(np.mean(cr)),
        "L_rand": float(np.mean(lr)),
        "gamma": float(gamma),
        "lambda": float(lam),
        "sigma": float(sigma),
        "is_small_world": bool(sigma > 1.0),
        "n_random_connected": len(cr),
    }
