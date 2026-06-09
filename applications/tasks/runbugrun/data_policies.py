"""Data policies for RunBugRun: split logic and sampling conventions.

The key function here is ``problem_id_disjoint_split``, which enforces the
in-distribution evaluation guarantee: no ``problem_id`` that appears in the
training set should appear in the evaluation set.

Background: RunBugRun is hierarchical — multiple submissions share a
``problem_id``. A row-shuffled split therefore leaks problem identity from
train to val, inflating apparent in-distribution pass@1. This function
produces a disjoint split by partitioning on ``problem_id`` first.

The cleanval training procedure (configs/cleanval.json) uses this function
to derive the validation set from the 50K training slice.
"""

from __future__ import annotations

from typing import Any


def problem_id_disjoint_split(
    dataset: list[dict],
    val_fraction: float = 0.05,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """Split a RunBugRun dataset ensuring no problem_id overlap.

    Parameters
    ----------
    dataset:
        List of dicts, each containing at least a ``"problem_id"`` key.
    val_fraction:
        Fraction of unique problem_ids to allocate to the validation set.
    seed:
        Random seed for reproducibility.

    Returns
    -------
    tuple[list[dict], list[dict]]
        ``(train_rows, val_rows)``. Rows from a val problem_id go entirely
        to val; rows from a train problem_id go entirely to train.
    """
    import random

    all_pids = sorted({row["problem_id"] for row in dataset})
    rng = random.Random(seed)
    rng.shuffle(all_pids)

    n_val = max(1, int(len(all_pids) * val_fraction))
    val_pids = set(all_pids[:n_val])

    train_rows = [r for r in dataset if r["problem_id"] not in val_pids]
    val_rows = [r for r in dataset if r["problem_id"] in val_pids]
    return train_rows, val_rows


def subsample_balanced(
    dataset: list[dict],
    n: int,
    seed: int = 42,
) -> list[dict]:
    """Sample up to ``n`` rows, preserving approximate problem_id balance.

    Parameters
    ----------
    dataset:
        List of dicts with ``"problem_id"`` key.
    n:
        Target number of rows.
    seed:
        Random seed.

    Returns
    -------
    list[dict]
        Subsampled rows.
    """
    import random
    from collections import defaultdict

    by_pid: dict[str, list] = defaultdict(list)
    for row in dataset:
        by_pid[row["problem_id"]].append(row)

    rng = random.Random(seed)
    pids = sorted(by_pid.keys())
    rng.shuffle(pids)

    result = []
    for pid in pids:
        rows = by_pid[pid]
        rng.shuffle(rows)
        result.extend(rows)
        if len(result) >= n:
            break

    return result[:n]
