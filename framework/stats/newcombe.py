"""Newcombe hybrid-score interval for a difference of two proportions.

Also provides the two-proportion z-test used to generate raw p-values before
Holm–Bonferroni correction.

Reference: Newcombe (1998), "Interval estimation for the difference between
independent proportions: comparison of eleven methods." Statistics in Medicine.
"""

from __future__ import annotations

import math

from .wilson import wilson_ci


def newcombe_difference_ci(
    k1: int,
    n1: int,
    k2: int,
    n2: int,
    z: float = 1.96,
) -> tuple[float, float, float]:
    """Newcombe-10 hybrid score interval for p1 − p2 (independent samples).

    Parameters
    ----------
    k1, n1:
        Successes and trials for group 1.
    k2, n2:
        Successes and trials for group 2.
    z:
        Normal quantile (default 1.96 ≈ 95% two-sided).

    Returns
    -------
    tuple[float, float, float]
        ``(difference, lower_bound, upper_bound)``.  Returns ``(0, 0, 0)``
        when either denominator is zero.
    """
    if n1 == 0 or n2 == 0:
        return (0.0, 0.0, 0.0)
    p1, l1, u1 = wilson_ci(k1, n1, z)
    p2, l2, u2 = wilson_ci(k2, n2, z)
    diff = p1 - p2
    lo = diff - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = diff + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return (diff, max(-1.0, lo), min(1.0, hi))


def two_proportion_z_test(
    k1: int, n1: int, k2: int, n2: int
) -> tuple[float, float]:
    """Two-sided z-test for H₀: p1 = p2.

    Uses the pooled proportion as the null standard error.

    Returns
    -------
    tuple[float, float]
        ``(z_statistic, p_value)``.  Returns ``(0, 1)`` when either
        denominator is zero or the pooled SE is zero.
    """
    if n1 == 0 or n2 == 0:
        return (0.0, 1.0)
    p1 = k1 / n1
    p2 = k2 / n2
    p_pool = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    if se == 0:
        return (0.0, 1.0)
    z_stat = (p1 - p2) / se
    p_value = 2 * (1 - 0.5 * (1 + math.erf(abs(z_stat) / math.sqrt(2))))
    return (z_stat, p_value)
