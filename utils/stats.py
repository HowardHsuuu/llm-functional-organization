"""
Statistical testing utilities.

- Permutation tests (null distributions)
- Bootstrap confidence intervals
- Effect sizes (Cohen's d)
"""

import numpy as np
from typing import Tuple, Optional


def bootstrap_ci(
    data: np.ndarray,
    statistic_fn=np.mean,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """
    Bootstrap confidence interval for a statistic.

    Returns:
        (point_estimate, ci_lower, ci_upper)
    """
    rng = np.random.RandomState(seed)
    n = len(data)
    point = statistic_fn(data)

    boot_stats = []
    for _ in range(n_bootstrap):
        sample = data[rng.randint(0, n, size=n)]
        boot_stats.append(statistic_fn(sample))

    boot_stats = np.array(boot_stats)
    alpha = 1 - confidence
    ci_lower = np.percentile(boot_stats, 100 * alpha / 2)
    ci_upper = np.percentile(boot_stats, 100 * (1 - alpha / 2))

    return float(point), float(ci_lower), float(ci_upper)


def cohens_d(group_a: np.ndarray, group_b: np.ndarray) -> float:
    """
    Compute Cohen's d effect size between two groups.

    d = (mean_a - mean_b) / pooled_std
    """
    n_a, n_b = len(group_a), len(group_b)
    mean_a, mean_b = group_a.mean(), group_b.mean()
    var_a, var_b = group_a.var(ddof=1), group_b.var(ddof=1)

    pooled_std = np.sqrt(
        ((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2)
    )

    return float((mean_a - mean_b) / (pooled_std + 1e-10))


def permutation_test_two_sample(
    group_a: np.ndarray,
    group_b: np.ndarray,
    statistic_fn=lambda a, b: a.mean() - b.mean(),
    n_permutations: int = 1000,
    seed: int = 42,
) -> Tuple[float, float]:
    """
    Two-sample permutation test.

    Returns:
        (observed_statistic, p_value)
    """
    rng = np.random.RandomState(seed)
    observed = statistic_fn(group_a, group_b)

    combined = np.concatenate([group_a, group_b])
    n_a = len(group_a)

    count = 0
    for _ in range(n_permutations):
        perm = rng.permutation(combined)
        perm_stat = statistic_fn(perm[:n_a], perm[n_a:])
        if abs(perm_stat) >= abs(observed):
            count += 1

    p_value = count / n_permutations
    return float(observed), float(p_value)
