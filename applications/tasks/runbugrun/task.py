"""RunBugRun task implementation.

Presents RunBugRun Python submissions as ``Sample`` objects for compression
method evaluation.

Hierarchical structure: RunBugRun has multiple submissions per ``problem_id``.
For correct in-distribution evaluation, use ``iid_on=["problem_id"]`` in
``make_eval_set`` so the train/eval split is problem-id-disjoint.
Using ``iid_on=[]`` (row-shuffled) is permitted but leaks problem identity
and inflates pass@1 by ~27 pp — see ``data_policies.problem_id_disjoint_split``.

Usage
-----
::

    from applications.tasks.runbugrun.task import RunBugRunTask
    from applications.tasks.runbugrun.data_policies import problem_id_disjoint_split

    train_task = RunBugRunTask.from_parquet("data/runbugrun_python/train_50k.parquet")
    eval_task  = RunBugRunTask.from_jsonl("data/runbugrun_python/eval_clean_200.jsonl")

    eval_set = make_eval_set(
        eval_task,
        train_set=train_task,
        iid_on=["problem_id"],
        prompt_format=pf,
    )
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from framework.core.task import Task, Sample

PROMPTS_DIR = Path(__file__).parent / "prompts"


def _load_prompt(name: str) -> str:
    path = PROMPTS_DIR / f"{name}.txt"
    return path.read_text().strip()


class RunBugRunTask(Task):
    """RunBugRun Python code-repair task.

    Parameters
    ----------
    records:
        Pre-loaded list of row dicts (each must have ``buggy_solution``,
        ``problem_id``, and optionally ``tests``).
    prompt_name:
        Prompt template file name (without ``.txt``) from ``prompts/``.
    tests_by_problem:
        Optional pre-loaded dict mapping ``problem_id`` → list of test dicts.
    """

    name = "runbugrun"
    hierarchical_axes = ["problem_id"]

    def __init__(
        self,
        records: list[dict],
        prompt_name: str = "assistant_stub",
        tests_by_problem: dict | None = None,
    ) -> None:
        self._records = records
        self._query = _load_prompt(prompt_name)
        self._tests = tests_by_problem or {}

    @classmethod
    def from_parquet(cls, path: str | Path, **kwargs) -> "RunBugRunTask":
        import pandas as pd
        df = pd.read_parquet(path)
        return cls(df.to_dict("records"), **kwargs)

    @classmethod
    def from_jsonl(cls, path: str | Path, **kwargs) -> "RunBugRunTask":
        records = []
        with open(path) as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        return cls(records, **kwargs)

    def __iter__(self) -> Iterator[Sample]:
        for row in self._records:
            pid = row.get("problem_id", row.get("task_id", ""))
            sid = row.get("submission_id", row.get("id", ""))
            sample_id = f"{pid}/{sid}" if sid else pid
            buggy = row.get("buggy_solution", row.get("input", ""))
            tests = self._tests.get(pid, row.get("tests", []))
            yield Sample(
                id=sample_id,
                context=buggy,
                query=self._query,
                reference=row.get("solution", ""),
                meta={
                    "problem_id": pid,
                    "submission_id": sid,
                    "language": row.get("language", "python"),
                    "tests": tests,
                },
            )

    def __len__(self) -> int:
        return len(self._records)
