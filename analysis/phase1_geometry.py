"""
Phase 1: Representation Geometry

Confirms that different task categories have stable, distinguishable
geometric representations in hidden state space.

Steps:
  1. Intra-task compactness (cosine to centroid)
  2a. Centroid difference method (pairwise cosine of mean-subtracted centroids)
  2b. LDA concept vectors (discriminative directions)
  2c. Centered SVD subspace analysis (principal angles)
  3. Comparison with brain predictions (Fedorenko framework)
  4. Layer-wise evolution (repeat Step 2a/2b across all layers)
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from itertools import combinations


# ===================================================================
# Step 1: Intra-task Compactness
# ===================================================================

def compute_compactness(hidden_states: np.ndarray, layer: int = -1) -> float:
    """
    Compute intra-task compactness as mean cosine similarity to centroid.

    Compactness_c = (1/N_c) * sum cos(h(x), mu_c)

    Args:
        hidden_states: (N, num_layers, hidden_size)
        layer: Which layer to analyze (-1 for last)

    Returns:
        Compactness score (0 to 1, higher = more compact)
    """
    H = hidden_states[:, layer, :]  # (N, D)
    centroid = H.mean(axis=0)  # (D,)

    # Cosine similarity of each sample to centroid
    centroid_norm = centroid / (np.linalg.norm(centroid) + 1e-10)
    H_norm = H / (np.linalg.norm(H, axis=1, keepdims=True) + 1e-10)

    cosines = H_norm @ centroid_norm  # (N,)
    return float(cosines.mean())


def compute_all_compactness(
    hidden_states_dict: Dict[str, np.ndarray],
    layer: int = -1,
    n_bootstrap: int = 0,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute compactness for all categories. If n_bootstrap > 0, include 95% CI."""
    results = {}
    for cat, hs in hidden_states_dict.items():
        score = compute_compactness(hs, layer)
        if n_bootstrap > 0:
            H = hs[:, layer, :]
            centroid = H.mean(axis=0)
            centroid_norm = centroid / (np.linalg.norm(centroid) + 1e-10)
            H_norm = H / (np.linalg.norm(H, axis=1, keepdims=True) + 1e-10)
            cosines = H_norm @ centroid_norm
            rng = np.random.RandomState(seed)
            boot = [cosines[rng.randint(0, len(cosines), len(cosines))].mean() for _ in range(n_bootstrap)]
            boot = np.array(boot)
            results[cat] = {
                "mean": score,
                "ci_lower": float(np.percentile(boot, 2.5)),
                "ci_upper": float(np.percentile(boot, 97.5)),
            }
        else:
            results[cat] = score
    return results


# ===================================================================
# Step 2a: Centroid Difference Method
# ===================================================================

def compute_centroids(
    hidden_states_dict: Dict[str, np.ndarray],
    layer: int = -1,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """
    Compute per-category centroids and global centroid.

    Returns:
        category_centroids: Dict[str, ndarray of shape (D,)]
        global_centroid: ndarray of shape (D,)
    """
    category_centroids = {}
    all_vectors = []

    for cat, hs in hidden_states_dict.items():
        H = hs[:, layer, :]  # (N, D)
        category_centroids[cat] = H.mean(axis=0)
        all_vectors.append(H)

    all_vectors = np.concatenate(all_vectors, axis=0)
    global_centroid = all_vectors.mean(axis=0)

    return category_centroids, global_centroid


def compute_centroid_differences(
    hidden_states_dict: Dict[str, np.ndarray],
    layer: int = -1,
) -> Dict[Tuple[str, str], float]:
    """
    Compute pairwise cosine similarity of centroid difference vectors.

    d_c = mu_c - mu_all (category-specific direction)
    Sim(i,j) = cos(d_i, d_j)

    Returns:
        Dict mapping (cat_i, cat_j) -> cosine similarity
    """
    centroids, global_centroid = compute_centroids(hidden_states_dict, layer)

    # Compute difference vectors
    diff_vectors = {}
    for cat, centroid in centroids.items():
        diff_vectors[cat] = centroid - global_centroid

    # Pairwise cosine similarity
    categories = list(diff_vectors.keys())
    results = {}
    for i, j in combinations(categories, 2):
        d_i = diff_vectors[i]
        d_j = diff_vectors[j]
        cos_sim = np.dot(d_i, d_j) / (
            np.linalg.norm(d_i) * np.linalg.norm(d_j) + 1e-10
        )
        results[(i, j)] = float(cos_sim)

    return results


# ===================================================================
# Step 2b: LDA Concept Vectors
# ===================================================================

def compute_lda_vector(
    positive_hs: np.ndarray,
    negative_hs: np.ndarray,
    layer: int = -1,
    regularization: float = 1e-4,
) -> np.ndarray:
    """
    Compute LDA direction that best separates positive vs. negative samples.

    Uses Fisher's LDA: w = S_w^{-1} (mu_+ - mu_-)
    where S_w = S_+ + S_- (within-class scatter)

    Args:
        positive_hs: (N_pos, num_layers, hidden_size) - target category
        negative_hs: (N_neg, num_layers, hidden_size) - all other categories
        layer: Which layer
        regularization: Regularization for matrix inversion

    Returns:
        LDA direction vector, normalized to unit length (D,)
    """
    H_pos = positive_hs[:, layer, :]  # (N_pos, D)
    H_neg = negative_hs[:, layer, :]  # (N_neg, D)

    mu_pos = H_pos.mean(axis=0)
    mu_neg = H_neg.mean(axis=0)

    # Within-class scatter matrices
    D = H_pos.shape[1]
    S_pos = (H_pos - mu_pos).T @ (H_pos - mu_pos) / len(H_pos)
    S_neg = (H_neg - mu_neg).T @ (H_neg - mu_neg) / len(H_neg)
    S_w = S_pos + S_neg + regularization * np.eye(D)

    # LDA direction
    mean_diff = mu_pos - mu_neg
    try:
        w = np.linalg.solve(S_w, mean_diff)
    except np.linalg.LinAlgError:
        # Fallback: use pseudo-inverse
        w = np.linalg.lstsq(S_w, mean_diff, rcond=None)[0]

    # Normalize
    w = w / (np.linalg.norm(w) + 1e-10)
    return w


def compute_lda_concept_vectors(
    hidden_states_dict: Dict[str, np.ndarray],
    layer: int = -1,
) -> Tuple[Dict[str, np.ndarray], Dict[Tuple[str, str], float]]:
    """
    Compute LDA concept vector for each category (one-vs-all).

    Returns:
        lda_vectors: Dict[str, ndarray of shape (D,)]
        pairwise_cosines: Dict[(str, str), float]
    """
    categories = list(hidden_states_dict.keys())
    lda_vectors = {}

    for cat in categories:
        positive = hidden_states_dict[cat]
        negative_parts = [
            hidden_states_dict[c] for c in categories if c != cat
        ]
        negative = np.concatenate(negative_parts, axis=0)
        lda_vectors[cat] = compute_lda_vector(positive, negative, layer)

    # Pairwise cosine similarity
    pairwise = {}
    for i, j in combinations(categories, 2):
        cos_sim = np.dot(lda_vectors[i], lda_vectors[j])
        pairwise[(i, j)] = float(cos_sim)

    return lda_vectors, pairwise


def compute_pairwise_lda(
    hidden_states_dict: Dict[str, np.ndarray],
    layer: int = -1,
) -> Dict[Tuple[str, str], float]:
    """
    Pairwise binary LDA: for each pair, compute d-prime separability.

    Low d-prime = overlapping (orthogonal/independent processing)
    High d-prime = separable (shared processing)
    """
    categories = list(hidden_states_dict.keys())
    results = {}

    for i, j in combinations(categories, 2):
        w = compute_lda_vector(
            hidden_states_dict[i],
            hidden_states_dict[j],
            layer=layer,
        )
        H_i = hidden_states_dict[i][:, layer, :]
        H_j = hidden_states_dict[j][:, layer, :]

        proj_i = H_i @ w
        proj_j = H_j @ w

        mu_diff = abs(proj_i.mean() - proj_j.mean())
        pooled_std = np.sqrt(0.5 * (proj_i.var() + proj_j.var()) + 1e-10)
        dprime = float(mu_diff / pooled_std)

        results[(i, j)] = dprime

    return results


def evaluate_brain_predictions_dprime(
    pairwise_dprime: Dict[Tuple[str, str], float],
) -> Dict[str, dict]:
    results = {}
    for pair, pred in BRAIN_PREDICTIONS.items():
        observed = pairwise_dprime.get(pair)
        if observed is None:
            observed = pairwise_dprime.get((pair[1], pair[0]))
        if observed is None:
            continue

        if pred["prediction"] == "orthogonal" or pred["prediction"] == "separated":
            match = observed < 2.0
        elif pred["prediction"] == "partial_overlap":
            match = 1.0 < observed < 4.0
        else:
            match = None

        key = f"{pair[0]}_vs_{pair[1]}"
        results[key] = {
            "method": "pairwise_lda_dprime",
            "predicted": pred["prediction"],
            "observed": round(observed, 4),
            "match": match,
            "description": pred["description"],
        }
    return results


# ===================================================================
# Step 2c: Centered SVD Subspace Analysis
# ===================================================================

def compute_subspace_basis(
    hidden_states: np.ndarray,
    layer: int = -1,
    k: int = 50,
    explained_variance_threshold: float = 0.9,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Compute subspace basis via centered SVD.

    H_centered = H - mu
    SVD -> use RIGHT singular vectors (V) as basis in R^D

    Args:
        hidden_states: (N, num_layers, hidden_size)
        layer: Which layer
        k: Max number of components
        explained_variance_threshold: Alternative to fixed k (use min k for this var)

    Returns:
        V_k: (D, k_effective) - subspace basis vectors
        explained_var_ratios: (k_effective,) - fraction of variance per component
        k_effective: actual number of components used
    """
    H = hidden_states[:, layer, :]  # (N, D)
    N, D = H.shape

    # Center
    mu = H.mean(axis=0)
    H_centered = H - mu

    # SVD: H_centered = U @ diag(sigma) @ Vt
    # V columns are principal directions in R^D
    # Use full_matrices=False for efficiency when N < D
    U, sigma, Vt = np.linalg.svd(H_centered, full_matrices=False)
    # Vt shape: (min(N,D), D) — rows are right singular vectors
    # V_k = Vt[:k].T gives (D, k) basis

    # Explained variance
    var_explained = sigma ** 2
    total_var = var_explained.sum()
    var_ratios = var_explained / (total_var + 1e-10)

    # Determine k_effective
    cumvar = np.cumsum(var_ratios)
    k_by_threshold = np.searchsorted(cumvar, explained_variance_threshold) + 1
    k_effective = min(k, k_by_threshold, len(sigma))

    V_k = Vt[:k_effective].T  # (D, k_effective)

    return V_k, var_ratios[:k_effective], k_effective


def compute_principal_angles(
    V_a: np.ndarray,
    V_b: np.ndarray,
) -> np.ndarray:
    """
    Compute principal angles between two subspaces.

    cos(theta_i) = sigma_i(V_a^T @ V_b)
    theta_1 <= theta_2 <= ... <= theta_k

    Args:
        V_a: (D, k_a) - orthonormal basis for subspace A
        V_b: (D, k_b) - orthonormal basis for subspace B

    Returns:
        principal_angles: array of angles in radians, sorted ascending
    """
    # Ensure orthonormal bases (SVD should give this, but verify)
    # QR decomposition to re-orthogonalize if needed
    Q_a, _ = np.linalg.qr(V_a)
    Q_b, _ = np.linalg.qr(V_b)

    # SVD of cross-product
    M = Q_a.T @ Q_b  # (k_a, k_b)
    _, sigmas, _ = np.linalg.svd(M)

    # Clamp for numerical stability
    sigmas = np.clip(sigmas, -1.0, 1.0)
    angles = np.arccos(sigmas)

    return np.sort(angles)


def compute_all_principal_angles(
    hidden_states_dict: Dict[str, np.ndarray],
    layer: int = -1,
    k: int = 50,
) -> Dict[Tuple[str, str], np.ndarray]:
    """
    Compute principal angles between all pairs of category subspaces.

    Returns:
        Dict mapping (cat_i, cat_j) -> array of principal angles (radians)
    """
    categories = list(hidden_states_dict.keys())

    # Compute subspace bases
    bases = {}
    for cat in categories:
        V_k, var_ratios, k_eff = compute_subspace_basis(
            hidden_states_dict[cat], layer, k
        )
        bases[cat] = V_k
        print(f"  {cat}: k_effective={k_eff}, "
              f"top-5 var explained: {var_ratios[:5].sum():.3f}")

    # Pairwise principal angles
    results = {}
    for i, j in combinations(categories, 2):
        angles = compute_principal_angles(bases[i], bases[j])
        results[(i, j)] = angles

    return results


# ===================================================================
# Step 3: Brain Predictions Comparison
# ===================================================================

# Expected relationships from Fedorenko et al.'s framework
BRAIN_PREDICTIONS = {
    ("language", "reasoning"): {
        "prediction": "orthogonal",
        "expected_cos": 0.0,
        "description": "Language ⊥ Multiple Demand (MD) network",
    },
    ("language", "tom"): {
        "prediction": "partial_overlap",
        "expected_cos": 0.3,  # Positive but not identical
        "description": "Language ~ ToM (functional coupling during comprehension)",
    },
    ("reasoning", "tom"): {
        "prediction": "orthogonal",
        "expected_cos": 0.0,
        "description": "Reasoning ⊥ ToM network",
    },
    ("emotion", "language"): {
        "prediction": "separated",
        "expected_cos": 0.0,
        "description": "Emotion network separated from Language",
    },
    ("emotion", "reasoning"): {
        "prediction": "separated",
        "expected_cos": 0.0,
        "description": "Emotion network separated from Reasoning",
    },
    ("emotion", "tom"): {
        "prediction": "separated",
        "expected_cos": 0.0,
        "description": "Emotion network separated from ToM",
    },
}


def evaluate_brain_predictions(
    pairwise_cosines: Dict[Tuple[str, str], float],
    method_name: str = "centroid_diff",
) -> Dict[str, dict]:
    """
    Compare observed pairwise cosine similarities against brain predictions.

    Returns:
        Dict with prediction name -> {predicted, observed, match, description}
    """
    results = {}

    for pair, pred in BRAIN_PREDICTIONS.items():
        # Try both orderings
        observed = pairwise_cosines.get(pair)
        if observed is None:
            observed = pairwise_cosines.get((pair[1], pair[0]))
        if observed is None:
            continue

        # Evaluate match
        expected = pred["expected_cos"]
        if pred["prediction"] == "orthogonal" or pred["prediction"] == "separated":
            match = abs(observed) < 0.3  # Near zero
        elif pred["prediction"] == "partial_overlap":
            match = observed > 0.1  # Positive correlation
        else:
            match = None

        key = f"{pair[0]}_vs_{pair[1]}"
        results[key] = {
            "method": method_name,
            "predicted": expected,
            "observed": round(observed, 4),
            "match": match,
            "description": pred["description"],
        }

    return results


# ===================================================================
# Step 3b: Pairwise Linear CKA
# ===================================================================

def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Compute linear CKA between two representation matrices.

    Args:
        X: (N, D1) — N samples, D1 dimensions
        Y: (N, D2) — N samples, D2 dimensions

    Returns:
        CKA score in [0, 1]. 0 = independent, 1 = identical structure.
    """
    X = X - X.mean(axis=0, keepdims=True)
    Y = Y - Y.mean(axis=0, keepdims=True)

    hsic_xy = np.linalg.norm(Y.T @ X, 'fro') ** 2
    hsic_xx = np.linalg.norm(X.T @ X, 'fro') ** 2
    hsic_yy = np.linalg.norm(Y.T @ Y, 'fro') ** 2

    denom = np.sqrt(hsic_xx * hsic_yy)
    if denom < 1e-10:
        return 0.0
    return float(hsic_xy / denom)


def compute_pairwise_cka(
    hidden_states_dict: Dict[str, np.ndarray],
    layer: int = -1,
) -> Dict[Tuple[str, str], float]:
    categories = list(hidden_states_dict.keys())
    results = {}
    for i, j in combinations(categories, 2):
        H_i = hidden_states_dict[i][:, layer, :]
        H_j = hidden_states_dict[j][:, layer, :]
        n = min(len(H_i), len(H_j))
        results[(i, j)] = linear_cka(H_i[:n], H_j[:n])
    return results


def evaluate_brain_predictions_cka(
    pairwise_cka: Dict[Tuple[str, str], float],
) -> Dict[str, dict]:
    results = {}
    for pair, pred in BRAIN_PREDICTIONS.items():
        observed = pairwise_cka.get(pair)
        if observed is None:
            observed = pairwise_cka.get((pair[1], pair[0]))
        if observed is None:
            continue

        if pred["prediction"] == "orthogonal" or pred["prediction"] == "separated":
            match = observed < 0.3
        elif pred["prediction"] == "partial_overlap":
            match = 0.1 < observed < 0.7
        else:
            match = None

        key = f"{pair[0]}_vs_{pair[1]}"
        results[key] = {
            "method": "cka",
            "predicted": pred["prediction"],
            "observed": round(observed, 4),
            "match": match,
            "description": pred["description"],
        }
    return results


# ===================================================================
# Step 3c: LDA Permutation Test
# ===================================================================

def permutation_test_brain_predictions(
    hidden_states_dict: Dict[str, np.ndarray],
    layer: int = -1,
    n_permutations: int = 500,
    seed: int = 42,
) -> dict:
    """
    Test whether LDA brain prediction matches exceed chance.
    Null: shuffle category labels, recompute LDA, count matches.
    """
    rng = np.random.RandomState(seed)
    categories = list(hidden_states_dict.keys())

    _, lda_cosines = compute_lda_concept_vectors(hidden_states_dict, layer=layer)
    brain_eval = evaluate_brain_predictions(lda_cosines, method_name="lda")
    observed_matches = sum(1 for v in brain_eval.values() if v.get("match"))

    all_H = np.concatenate([hidden_states_dict[c][:, layer, :] for c in categories], axis=0)
    labels = []
    for c in categories:
        labels.extend([c] * len(hidden_states_dict[c]))
    labels = np.array(labels)

    null_matches = []
    for _ in range(n_permutations):
        perm_labels = rng.permutation(labels)
        perm_dict = {}
        for c in categories:
            mask = perm_labels == c
            perm_dict[c] = all_H[mask][:, np.newaxis, :]

        _, perm_cosines = compute_lda_concept_vectors(perm_dict, layer=0)
        perm_eval = evaluate_brain_predictions(perm_cosines, method_name="lda")
        null_matches.append(sum(1 for v in perm_eval.values() if v.get("match")))

    null_matches = np.array(null_matches)
    p_value = float((null_matches >= observed_matches).mean())

    return {
        "observed_matches": observed_matches,
        "null_mean": float(null_matches.mean()),
        "null_std": float(null_matches.std()),
        "p_value": p_value,
        "n_permutations": n_permutations,
    }


# ===================================================================
# Step 4: Layer-wise Evolution
# ===================================================================

def compute_layer_evolution(
    hidden_states_dict: Dict[str, np.ndarray],
    method: str = "centroid_diff",
) -> Dict[Tuple[str, str], np.ndarray]:
    """
    Compute pairwise cosine similarity across all layers.

    Args:
        hidden_states_dict: Dict[str, ndarray of shape (N, num_layers, D)]
        method: "centroid_diff" or "lda"

    Returns:
        Dict mapping (cat_i, cat_j) -> array of shape (num_layers,)
    """
    # Get number of layers from any category
    first_key = list(hidden_states_dict.keys())[0]
    num_layers = hidden_states_dict[first_key].shape[1]
    categories = list(hidden_states_dict.keys())
    pairs = list(combinations(categories, 2))

    results = {pair: np.zeros(num_layers) for pair in pairs}

    for layer_idx in range(num_layers):
        if method == "centroid_diff":
            cosines = compute_centroid_differences(hidden_states_dict, layer=layer_idx)
        elif method == "lda":
            _, cosines = compute_lda_concept_vectors(hidden_states_dict, layer=layer_idx)
        elif method == "cka":
            cosines = compute_pairwise_cka(hidden_states_dict, layer=layer_idx)
        else:
            raise ValueError(f"Unknown method: {method}")

        for pair in pairs:
            val = cosines.get(pair) or cosines.get((pair[1], pair[0]), 0.0)
            results[pair][layer_idx] = val

    return results


# ===================================================================
# Step 2d: t-SNE
# ===================================================================

def compute_tsne(
    hidden_states_dict: Dict[str, np.ndarray],
    layer: int = -1,
    perplexity: int = 30,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Compute t-SNE 2D embedding of last-layer hidden states."""
    from sklearn.manifold import TSNE
    categories = list(hidden_states_dict.keys())
    all_H = []
    labels = []
    for cat in categories:
        H = hidden_states_dict[cat][:, layer, :]
        all_H.append(H)
        labels.extend([cat] * len(H))
    all_H = np.concatenate(all_H, axis=0)
    perplexity = min(perplexity, len(all_H) - 1)
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=seed)
    coords = tsne.fit_transform(all_H)
    return coords, np.array(labels), categories


# ===================================================================
# Run all Phase 1 analyses
# ===================================================================

def run_phase1(
    hidden_states_dict: Dict[str, np.ndarray],
    analysis_layer: int = -1,
    svd_k: int = 50,
    n_bootstrap: int = 0,
) -> dict:
    """
    Run complete Phase 1 analysis.

    Returns:
        Dict with all results organized by step
    """
    print("=" * 60)
    print("Phase 1: Representation Geometry")
    print("=" * 60)

    results = {}

    # Step 1: Compactness
    print("\n--- Step 1: Intra-task Compactness ---")
    compactness = compute_all_compactness(hidden_states_dict, layer=analysis_layer, n_bootstrap=n_bootstrap)
    for cat, val in compactness.items():
        if isinstance(val, dict):
            print(f"  {cat}: {val['mean']:.4f} [{val['ci_lower']:.4f}, {val['ci_upper']:.4f}]")
        else:
            print(f"  {cat}: {val:.4f}")
    results["compactness"] = compactness

    # Step 2a: Centroid Difference
    print("\n--- Step 2a: Centroid Difference ---")
    centroid_cosines = compute_centroid_differences(
        hidden_states_dict, layer=analysis_layer
    )
    for pair, cos_sim in centroid_cosines.items():
        print(f"  {pair[0]} vs {pair[1]}: cos = {cos_sim:.4f}")
    results["centroid_diff"] = centroid_cosines

    # Step 2b: LDA Concept Vectors
    print("\n--- Step 2b: LDA Concept Vectors ---")
    lda_vectors, lda_cosines = compute_lda_concept_vectors(
        hidden_states_dict, layer=analysis_layer
    )
    for pair, cos_sim in lda_cosines.items():
        print(f"  {pair[0]} vs {pair[1]}: cos = {cos_sim:.4f}")
    results["lda_cosines"] = lda_cosines

    # Step 2c: SVD Subspace Analysis
    print(f"\n--- Step 2c: SVD Subspace Analysis (k={svd_k}) ---")
    principal_angles = compute_all_principal_angles(
        hidden_states_dict, layer=analysis_layer, k=svd_k
    )
    for pair, angles in principal_angles.items():
        angles_deg = np.degrees(angles)
        print(f"  {pair[0]} vs {pair[1]}:")
        print(f"    Min angle: {angles_deg[0]:.1f}°, "
              f"Max angle: {angles_deg[-1]:.1f}°, "
              f"Median: {np.median(angles_deg):.1f}°")
    results["principal_angles"] = {
        str(k): v.tolist() for k, v in principal_angles.items()
    }

    # Step 2d: t-SNE
    print("\n--- Step 2d: t-SNE ---")
    try:
        coords, labels, categories = compute_tsne(hidden_states_dict, layer=analysis_layer)
        results["tsne"] = {"coords": coords.tolist(), "labels": labels.tolist()}
        print(f"  Computed t-SNE embedding: {coords.shape}")
    except ImportError:
        print("  sklearn not installed, skipping t-SNE")

    # Step 3: Brain Predictions (both methods)
    print("\n--- Step 3: Brain Predictions Comparison ---")
    brain_eval_centroid = evaluate_brain_predictions(centroid_cosines, method_name="centroid_diff")
    brain_eval_lda = evaluate_brain_predictions(lda_cosines, method_name="lda")

    print("  [centroid_diff]")
    cd_matches = 0
    for name, res in brain_eval_centroid.items():
        print(f"    {res['description']}: observed={res['observed']}, match={res['match']}")
        if res["match"]:
            cd_matches += 1
    print(f"    -> {cd_matches}/{len(brain_eval_centroid)} matched")

    print("  [lda]")
    lda_matches = 0
    for name, res in brain_eval_lda.items():
        print(f"    {res['description']}: observed={res['observed']}, match={res['match']}")
        if res["match"]:
            lda_matches += 1
    print(f"    -> {lda_matches}/{len(brain_eval_lda)} matched")

    results["brain_predictions_centroid"] = brain_eval_centroid
    results["brain_predictions_lda"] = brain_eval_lda

    # Step 3b: Pairwise Linear CKA
    print("\n--- Step 3b: Pairwise Linear CKA ---")
    cka_results = compute_pairwise_cka(hidden_states_dict, layer=analysis_layer)
    for pair, cka_val in cka_results.items():
        print(f"  {pair[0]} vs {pair[1]}: CKA = {cka_val:.4f}")
    results["pairwise_cka"] = {str(k): v for k, v in cka_results.items()}

    brain_eval_cka = evaluate_brain_predictions_cka(cka_results)
    cka_matches = sum(1 for v in brain_eval_cka.values() if v.get("match"))
    print(f"  -> {cka_matches}/{len(brain_eval_cka)} matched")
    results["brain_predictions_cka"] = brain_eval_cka

    # Step 3b2: Pairwise LDA d-prime
    print("\n--- Step 3b2: Pairwise LDA d-prime ---")
    dprime_results = compute_pairwise_lda(hidden_states_dict, layer=analysis_layer)
    for pair, dp in dprime_results.items():
        print(f"  {pair[0]} vs {pair[1]}: d' = {dp:.4f}")
    results["pairwise_dprime"] = {str(k): v for k, v in dprime_results.items()}

    brain_eval_dp = evaluate_brain_predictions_dprime(dprime_results)
    dp_matches = sum(1 for v in brain_eval_dp.values() if v.get("match"))
    print(f"  -> {dp_matches}/{len(brain_eval_dp)} matched")
    results["brain_predictions_dprime"] = brain_eval_dp

    # Step 3c: LDA Permutation Test
    print("\n--- Step 3c: LDA Brain Predictions Permutation Test ---")
    n_lda_perm = 50 if svd_k <= 10 else 200
    lda_perm = permutation_test_brain_predictions(hidden_states_dict, layer=analysis_layer, n_permutations=n_lda_perm)
    print(f"  Observed matches: {lda_perm['observed_matches']}/6")
    print(f"  Null distribution: {lda_perm['null_mean']:.2f} ± {lda_perm['null_std']:.2f}")
    print(f"  p-value: {lda_perm['p_value']:.4f}")
    results["lda_permutation_test"] = lda_perm

    # Step 4: Layer Evolution (centroid_diff)
    print("\n--- Step 4a: Layer-wise Evolution (centroid_diff) ---")
    layer_evo_cd = compute_layer_evolution(hidden_states_dict, method="centroid_diff")
    for pair, curve in layer_evo_cd.items():
        peak_layer = np.argmax(np.abs(curve))
        print(f"  {pair[0]} vs {pair[1]}: "
              f"peak at layer {peak_layer} "
              f"(cos = {curve[peak_layer]:.4f})")
    results["layer_evolution_centroid"] = {
        str(k): v.tolist() for k, v in layer_evo_cd.items()
    }

    # Step 4b: Layer Evolution (LDA)
    print("\n--- Step 4b: Layer-wise Evolution (LDA) ---")
    layer_evo_lda = compute_layer_evolution(hidden_states_dict, method="lda")
    for pair, curve in layer_evo_lda.items():
        peak_layer = np.argmax(np.abs(curve))
        print(f"  {pair[0]} vs {pair[1]}: "
              f"peak at layer {peak_layer} "
              f"(cos = {curve[peak_layer]:.4f})")
    results["layer_evolution_lda"] = {
        str(k): v.tolist() for k, v in layer_evo_lda.items()
    }

    return results


def run_restricted_geometry(
    hidden_states_dict: Dict[str, np.ndarray],
    neuron_sets: Dict[str, List[int]],
    analysis_layer: int = -1,
) -> dict:
    """
    Re-run brain predictions on dimension-restricted hidden states.
    Uses union of all networks' selected dimensions.
    """
    print("\n" + "=" * 60)
    print("Restricted Geometry Analysis (Phase 2 dimensions only)")
    print("=" * 60)

    categories = list(hidden_states_dict.keys())
    available = [c for c in categories if c in neuron_sets]

    all_dims = set()
    for dims in neuron_sets.values():
        all_dims.update(dims)
    all_dims = sorted(all_dims)
    print(f"  Union of all network dims: {len(all_dims)} / {hidden_states_dict[available[0]].shape[2]}")

    restricted_hs = {}
    for cat in available:
        H = hidden_states_dict[cat][:, analysis_layer, :]
        restricted_hs[cat] = H[:, all_dims][:, np.newaxis, :]

    print("\n--- Restricted Centroid Difference ---")
    centroid_cosines = compute_centroid_differences(restricted_hs, layer=0)
    for pair, cos_sim in centroid_cosines.items():
        print(f"  {pair[0]} vs {pair[1]}: cos = {cos_sim:.4f}")

    brain_eval_cd = evaluate_brain_predictions(centroid_cosines, method_name="centroid_diff_restricted")
    cd_matches = sum(1 for v in brain_eval_cd.values() if v.get("match"))
    print(f"  -> {cd_matches}/{len(brain_eval_cd)} matched")

    print("\n--- Restricted LDA ---")
    _, lda_cosines = compute_lda_concept_vectors(restricted_hs, layer=0)
    for pair, cos_sim in lda_cosines.items():
        print(f"  {pair[0]} vs {pair[1]}: cos = {cos_sim:.4f}")

    brain_eval_lda = evaluate_brain_predictions(lda_cosines, method_name="lda_restricted")
    lda_matches = sum(1 for v in brain_eval_lda.values() if v.get("match"))
    print(f"  -> {lda_matches}/{len(brain_eval_lda)} matched")

    print("\n--- Restricted CKA ---")
    cka_results = compute_pairwise_cka(restricted_hs, layer=0)
    for pair, cka_val in cka_results.items():
        print(f"  {pair[0]} vs {pair[1]}: CKA = {cka_val:.4f}")
    brain_eval_cka = evaluate_brain_predictions_cka(cka_results)
    cka_matches = sum(1 for v in brain_eval_cka.values() if v.get("match"))
    print(f"  -> {cka_matches}/{len(brain_eval_cka)} matched")

    return {
        "n_dims_used": len(all_dims),
        "centroid_diff_restricted": {str(k): v for k, v in centroid_cosines.items()},
        "lda_restricted": {str(k): v for k, v in lda_cosines.items()},
        "cka_restricted": {str(k): v for k, v in cka_results.items()},
        "brain_predictions_centroid_restricted": brain_eval_cd,
        "brain_predictions_lda_restricted": brain_eval_lda,
        "brain_predictions_cka_restricted": brain_eval_cka,
    }