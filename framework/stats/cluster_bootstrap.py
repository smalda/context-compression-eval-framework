"""Cluster bootstrap confidence interval for the mean of binary observations.

The cluster bootstrap resamples whole *clusters* (e.g. all submissions for a
given problem_id) with replacement rather than individual rows, producing
confidence intervals that respect within-cluster correlation.  The clustering
axis is a parameter, not hardcoded to any specific column.

Usage
-----
::

    from framework.stats.cluster_bootstrap import cluster_bootstrap_ci

    ci = cluster_bootstrap_ci(
        observations=[1, 0, 1, 1, 0],
        clusters=["p1", "p1", "p2", "p2", "p3"],
        n_iter=2000,
    )
    print(ci)  # (point_estimate, lower_95, upper_95)
"""

from __future__ import annotations

import random
from collections import defaultdict


def cluster_bootstrap_ci(
    observations: list[int],
    clusters: list,
    n_iter: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Cluster bootstrap CI for the mean of binary observations.

    Parameters
    ----------
    observations:
        A list of ``{0, 1}`` values (one per row).
    clusters:
        A list of cluster identifiers, parallel to ``observations``.  Rows with
        the same cluster id are resampled together.  The clustering axis is
        supplied by the caller (e.g. ``"problem_id"`` for RunBugRun).
    n_iter:
        Number of bootstrap resamples.
    seed:
        Random seed for reproducibility.
    alpha:
        Significance level; returns the ``(alpha/2, 1-alpha/2)`` percentile
        interval.  Default 0.05 → 95% CI.

    Returns
    -------
    tuple[float, float, float]
        ``(point_estimate, lower_bound, upper_bound)``.  Returns
        ``(0, 0, 0)`` for empty input.
    """
    if not observations:
        return (0.0, 0.0, 0.0)

    by_cluster: dict = defaultdict(list)
    for obs, c in zip(observations, clusters):
        by_cluster[c].append(obs)
    cluster_ids = list(by_cluster.keys())
    n_clusters = len(cluster_ids)

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_iter):
        sampled = [rng.choice(cluster_ids) for _ in range(n_clusters)]
        pool: list[int] = []
        for c in sampled:
            pool.extend(by_cluster[c])
        if pool:
            boot_means.append(sum(pool) / len(pool))

    point = sum(observations) / len(observations)
    if not boot_means:
        return (point, point, point)

    boot_means.sort()
    lo_idx = max(0, int((alpha / 2) * len(boot_means)))
    hi_idx = min(len(boot_means) - 1, int((1 - alpha / 2) * len(boot_means)))
    return (point, boot_means[lo_idx], boot_means[hi_idx])
