"""Holm–Bonferroni step-down correction for a family of p-values.

Reference: Holm (1979), "A simple sequentially rejective multiple test
procedure." Scandinavian Journal of Statistics.
"""

from __future__ import annotations


def holm_bonferroni(
    p_values: dict[str, float],
) -> dict[str, dict]:
    """Apply Holm step-down correction to a mapping of label → p-value.

    The correction is applied over the entire family supplied; every hypothesis
    in the family must be included for the correction to be valid.

    Parameters
    ----------
    p_values:
        ``{label: raw_p_value}`` for every hypothesis in the family.

    Returns
    -------
    dict[str, dict]
        ``{label: {"p_raw", "p_corrected", "rejected_at_0.05", "rank",
        "family_size"}}`` for each label.  ``p_corrected`` is monotone
        non-decreasing (the step-down property is enforced).
    """
    m = len(p_values)
    sorted_items = sorted(p_values.items(), key=lambda kv: kv[1])
    result: dict[str, dict] = {}
    running_max = 0.0
    for rank, (label, p_raw) in enumerate(sorted_items, start=1):
        corrected = min(1.0, p_raw * (m - rank + 1))
        running_max = max(running_max, corrected)
        result[label] = {
            "p_raw": p_raw,
            "p_corrected": running_max,
            "rejected_at_0.05": running_max < 0.05,
            "rank": rank,
            "family_size": m,
        }
    return result
