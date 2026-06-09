"""Wilson score confidence interval for a single binomial proportion.

Reference: Wilson (1927), "Probable inference, the law of succession, and
statistical inference." Journal of the American Statistical Association.
"""

from __future__ import annotations

import math


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Compute a Wilson score 95% CI for a binomial proportion.

    Parameters
    ----------
    k:
        Number of successes.
    n:
        Total number of trials.
    z:
        Normal quantile (default 1.96 ≈ 95% two-sided).

    Returns
    -------
    tuple[float, float, float]
        ``(point_estimate, lower_bound, upper_bound)``.  All values are in
        [0, 1].  Returns ``(0, 0, 0)`` when ``n == 0``.
    """
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (p, max(0.0, center - radius), min(1.0, center + radius))
