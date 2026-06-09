"""Statistical primitives, one module per primitive.

  - ``wilson``           : Wilson score interval for a single proportion.
  - ``newcombe``         : Newcombe hybrid-score interval for a difference of
                           two independent proportions.
  - ``holm``             : Holm-Bonferroni step-down correction for a family
                           of p-values.
  - ``cluster_bootstrap``: cluster bootstrap CI, parameterized by the
                           clustering axis (not hardcoded to any column).
"""

from .wilson import wilson_ci
from .newcombe import newcombe_difference_ci, two_proportion_z_test
from .holm import holm_bonferroni
from .cluster_bootstrap import cluster_bootstrap_ci

__all__ = [
    "wilson_ci",
    "newcombe_difference_ci",
    "two_proportion_z_test",
    "holm_bonferroni",
    "cluster_bootstrap_ci",
]
