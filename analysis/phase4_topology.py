"""
Phase 4: Network Topology & Brain-likeness Score

Analyzes the graph structure of the functional connectivity matrix:
  - Modularity (Q) via Louvain community detection
  - Small-world index (σ)
  - Rich-club coefficient
  - Brain-likeness composite score

Requires: pip install networkx python-louvain
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from itertools import combinations


def build_sparse_graph(
    W: np.ndarray,
    threshold_percentile: float = 95,
):
    """
    Threshold connectivity matrix to build sparse graph.

    Args:
        W: (N, N) connectivity matrix
        threshold_percentile: Keep top X% of edges by absolute weight

    Returns:
        G: networkx Graph
        threshold_value: The cutoff value used
    """
    import networkx as nx

    W_pos = W.copy()
    np.fill_diagonal(W_pos, 0)
    # [FIX-ABS-CORR 2025-04] use |W| so anti-correlated neurons
    # (target-preferring vs control-preferring in the same domain
    # under abs-t selection) still form within-network edges.
    W_pos = np.abs(W_pos)

    upper_tri = W_pos[np.triu_indices_from(W_pos, k=1)]
    threshold_value = np.percentile(upper_tri, threshold_percentile)

    G = nx.Graph()
    N = W.shape[0]
    G.add_nodes_from(range(N))

    for i in range(N):
        for j in range(i + 1, N):
            if W_pos[i, j] >= threshold_value:
                G.add_edge(i, j, weight=float(W_pos[i, j]))

    print(f"  Threshold: {threshold_value:.4f} (top {100 - threshold_percentile:.0f}%)")
    print(f"  Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
    print(f"  Density: {nx.density(G):.4f}")

    return G, threshold_value


# ===================================================================
# Modularity Analysis
# ===================================================================

def compute_modularity(
    G,
    neuron_labels: List[Tuple[str, int]],
) -> dict:
    """
    Compute modularity using Louvain community detection,
    then compare detected communities to task labels.

    Returns:
        Dict with modularity Q, communities, and label agreement
    """
    import networkx as nx

    try:
        import community as community_louvain
        partition = community_louvain.best_partition(G)
    except ImportError:
        print("  [WARNING] python-louvain not installed. Using greedy modularity.")
        communities = nx.community.greedy_modularity_communities(G)
        partition = {}
        for comm_idx, comm in enumerate(communities):
            for node in comm:
                partition[node] = comm_idx

    # Compute modularity Q
    communities_list = {}
    for node, comm in partition.items():
        communities_list.setdefault(comm, set()).add(node)
    Q = nx.community.modularity(
        G, list(communities_list.values())
    )

    # Compare detected communities to task labels
    task_labels = [cat for cat, _ in neuron_labels]
    categories = sorted(set(task_labels))

    # Normalized Mutual Information between partition and task labels
    nmi = _compute_nmi(
        [partition.get(i, -1) for i in range(len(neuron_labels))],
        [categories.index(cat) for cat, _ in neuron_labels],
    )

    return {
        "modularity_Q": float(Q),
        "n_communities": len(communities_list),
        "community_sizes": {
            str(k): len(v) for k, v in communities_list.items()
        },
        "nmi_with_task_labels": float(nmi),
        "partition": partition,
    }


def _compute_nmi(labels_a: list, labels_b: list) -> float:
    """Compute Normalized Mutual Information between two labelings."""
    from collections import Counter
    import math

    n = len(labels_a)
    if n == 0:
        return 0.0

    # Joint and marginal distributions
    joint = Counter(zip(labels_a, labels_b))
    margin_a = Counter(labels_a)
    margin_b = Counter(labels_b)

    # MI
    mi = 0.0
    for (a, b), count in joint.items():
        p_ab = count / n
        p_a = margin_a[a] / n
        p_b = margin_b[b] / n
        if p_ab > 0:
            mi += p_ab * math.log(p_ab / (p_a * p_b))

    # Entropies
    h_a = -sum((c / n) * math.log(c / n) for c in margin_a.values() if c > 0)
    h_b = -sum((c / n) * math.log(c / n) for c in margin_b.values() if c > 0)

    if h_a + h_b == 0:
        return 0.0

    return 2 * mi / (h_a + h_b)


# ===================================================================
# Small-World Index
# ===================================================================

def compute_small_world_index(
    G,
    n_random: int = 100,
    seed: int = 42,
) -> dict:
    """
    Compute small-world index σ = (C/C_rand) / (L/L_rand).

    σ > 1 indicates small-world organization.

    Args:
        G: networkx Graph
        n_random: Number of random graphs for comparison
        seed: Random seed

    Returns:
        Dict with C, L, C_rand, L_rand, sigma
    """
    import networkx as nx

    # Only use largest connected component
    if not nx.is_connected(G):
        largest_cc = max(nx.connected_components(G), key=len)
        G_cc = G.subgraph(largest_cc).copy()
        print(f"  Using largest connected component: {G_cc.number_of_nodes()} nodes")
    else:
        G_cc = G

    if G_cc.number_of_nodes() < 10:
        print("  [WARNING] Graph too small for meaningful small-world analysis")
        return {"sigma": None, "reason": "graph_too_small"}

    # Clustering coefficient and average path length
    C = nx.average_clustering(G_cc)
    try:
        L = nx.average_shortest_path_length(G_cc)
    except nx.NetworkXError:
        return {"sigma": None, "reason": "disconnected"}

    # Random graph comparison (Erdos-Renyi with same n, m)
    n = G_cc.number_of_nodes()
    m = G_cc.number_of_edges()
    rng = np.random.RandomState(seed)

    C_rands = []
    L_rands = []
    for i in range(n_random):
        G_rand = nx.gnm_random_graph(n, m, seed=rng.randint(0, 1e8))
        if nx.is_connected(G_rand):
            C_rands.append(nx.average_clustering(G_rand))
            L_rands.append(nx.average_shortest_path_length(G_rand))

    if len(C_rands) < 10:
        print(f"  [WARNING] Only {len(C_rands)} connected random graphs generated")
        if len(C_rands) == 0:
            return {"sigma": None, "reason": "random_graphs_disconnected"}

    C_rand = np.mean(C_rands)
    L_rand = np.mean(L_rands)

    # Small-world index
    gamma = C / (C_rand + 1e-10)  # Clustering ratio
    lam = L / (L_rand + 1e-10)    # Path length ratio
    sigma = gamma / (lam + 1e-10)

    return {
        "C": float(C),
        "L": float(L),
        "C_rand": float(C_rand),
        "L_rand": float(L_rand),
        "gamma": float(gamma),
        "lambda": float(lam),
        "sigma": float(sigma),
        "is_small_world": sigma > 1.0,
        "n_random_connected": len(C_rands),
    }


# ===================================================================
# Rich-Club Coefficient
# ===================================================================

def compute_rich_club(G) -> dict:
    """
    Compute rich-club coefficient: connectivity density among high-degree nodes.

    Returns:
        Dict with rich_club_coefficients at various degree thresholds
    """
    import networkx as nx

    if G.number_of_edges() == 0:
        return {"rich_club": {}, "reason": "no_edges"}

    rc = nx.rich_club_coefficient(G, normalized=False)

    # Also compute normalized version (vs random graph)
    # For speed, just report raw values
    return {
        "rich_club_raw": {int(k): float(v) for k, v in rc.items()},
        "max_degree": max(dict(G.degree()).values()) if G.number_of_nodes() > 0 else 0,
    }


# ===================================================================
# Brain-Likeness Score
# ===================================================================

def compute_brain_likeness_score(
    modularity_result: dict,
    small_world_result: dict,
    brain_prediction_result: dict = None,
) -> dict:
    """
    Composite brain-likeness score.

    Components:
    1. Functional specialization: NMI between communities and task labels (0-1)
    2. Small-world: σ > 1 is brain-like (capped contribution)
    3. Brain prediction accuracy: fraction of Fedorenko predictions matched

    Score = weighted average of components.
    """
    scores = {}

    # Component 1: Functional specialization
    nmi = modularity_result.get("nmi_with_task_labels", 0)
    scores["specialization"] = nmi

    # Component 2: Small-world
    sigma = small_world_result.get("sigma")
    if sigma is not None and sigma > 0:
        # Score: 0 if σ≤1, increases up to 1 for σ≥2
        scores["small_world"] = min(1.0, max(0.0, sigma - 1.0))
    else:
        scores["small_world"] = 0.0

    # Component 3: Brain predictions (if available)
    if brain_prediction_result:
        matches = [
            v["match"] for v in brain_prediction_result.values()
            if v["match"] is not None
        ]
        scores["brain_predictions"] = sum(matches) / len(matches) if matches else 0

    # Weighted composite
    weights = {
        "specialization": 0.4,
        "small_world": 0.3,
        "brain_predictions": 0.3,
    }

    total_weight = sum(weights[k] for k in scores)
    composite = sum(scores[k] * weights[k] for k in scores) / total_weight

    return {
        "component_scores": scores,
        "weights": {k: v for k, v in weights.items() if k in scores},
        "composite_score": float(composite),
    }


# ===================================================================
# Run Phase 4
# ===================================================================

def run_phase4(
    connectivity_matrix: np.ndarray,
    neuron_labels: List[Tuple[str, int]],
    brain_prediction_result: dict = None,
    threshold_percentile: float = 95,
    n_random_graphs: int = 100,
) -> dict:
    """
    Run complete Phase 4 analysis.

    Returns:
        Dict with all topology metrics and brain-likeness score
    """
    print("=" * 60)
    print("Phase 4: Network Topology & Brain-likeness Score")
    print("=" * 60)

    results = {}

    # Build sparse graph
    print("\n--- Building Sparse Graph ---")
    G, threshold = build_sparse_graph(
        connectivity_matrix, threshold_percentile
    )
    results["graph_stats"] = {
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "threshold": float(threshold),
    }

    # Modularity
    print("\n--- Modularity Analysis ---")
    mod_result = compute_modularity(G, neuron_labels)
    print(f"  Modularity Q = {mod_result['modularity_Q']:.4f}")
    print(f"  N communities = {mod_result['n_communities']}")
    print(f"  NMI with task labels = {mod_result['nmi_with_task_labels']:.4f}")
    results["modularity"] = {
        k: v for k, v in mod_result.items() if k != "partition"
    }

    # Small-world
    print(f"\n--- Small-World Index (n_random={n_random_graphs}) ---")
    sw_result = compute_small_world_index(G, n_random=n_random_graphs)
    if sw_result.get("sigma") is not None:
        print(f"  C = {sw_result['C']:.4f} (random: {sw_result['C_rand']:.4f})")
        print(f"  L = {sw_result['L']:.4f} (random: {sw_result['L_rand']:.4f})")
        print(f"  σ = {sw_result['sigma']:.4f} "
              f"({'small-world' if sw_result['is_small_world'] else 'not small-world'})")
    else:
        print(f"  Could not compute: {sw_result.get('reason', 'unknown')}")
    results["small_world"] = sw_result

    # Rich-club
    print("\n--- Rich-Club Coefficient ---")
    rc_result = compute_rich_club(G)
    rc_raw = rc_result.get("rich_club_raw", {})
    if rc_raw:
        max_k = max(rc_raw.keys())
        print(f"  Max degree: {rc_result['max_degree']}")
        print(f"  Rich-club at k=1: {rc_raw.get(1, 'N/A')}")
    results["rich_club"] = rc_result

    # Brain-likeness score
    print("\n--- Brain-Likeness Score ---")
    bl_result = compute_brain_likeness_score(
        mod_result, sw_result, brain_prediction_result
    )
    for comp, score in bl_result["component_scores"].items():
        print(f"  {comp}: {score:.4f}")
    print(f"  COMPOSITE: {bl_result['composite_score']:.4f}")
    results["brain_likeness"] = bl_result

    return results