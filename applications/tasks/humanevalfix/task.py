"""HumanEvalFix task implementation.

Loads the HumanEvalPack dataset (bigcode/humanevalpack) and presents each
problem as a ``Sample`` where:
  - ``context`` = prompt + buggy_solution (the full buggy function)
  - ``query``   = the fix instruction (loaded from prompts/)
  - ``reference`` = prompt + canonical_solution

Hierarchical axes: none within a single language (each row is independent).
For multilingual runs, ``language`` can be used as a stratum axis.

Usage
-----
::

    from applications.tasks.humanevalfix.task import HumanEvalFixTask

    task = HumanEvalFixTask(language="python", prompt_name="g_assistant_stub")
    eval_set = make_eval_set(task, train_set=None, iid_on=[], prompt_format=pf)
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from framework.core.task import Task, Sample

PROMPTS_DIR = Path(__file__).parent / "prompts"

_LANG_TO_HEPACK = {
    "python": "python", "javascript": "js", "java": "java",
    "go": "go", "cpp": "cpp",
}


def _load_prompt(name: str) -> str:
    path = PROMPTS_DIR / f"{name}.txt"
    return path.read_text().strip()


class HumanEvalFixTask(Task):
    """HumanEvalFix evaluation task for a single language.

    Parameters
    ----------
    language:
        One of ``python``, ``javascript``, ``java``, ``go``, ``cpp``.
    prompt_name:
        Name of the prompt template file (without ``.txt``) in
        ``applications/tasks/humanevalfix/prompts/``.
    """

    name = "humanevalfix"
    hierarchical_axes = ["language"]

    def __init__(self, language: str = "python", prompt_name: str = "g_assistant_stub") -> None:
        self.language = language
        self._prompt_name = prompt_name
        self._query = _load_prompt(prompt_name)
        self._data = None

    def _load(self) -> list:
        if self._data is not None:
            return self._data
        from datasets import load_dataset
        subset = _LANG_TO_HEPACK[self.language]
        ds = load_dataset("bigcode/humanevalpack", subset, split="test")
        self._data = list(ds)
        return self._data

    def __iter__(self) -> Iterator[Sample]:
        for ex in self._load():
            yield Sample(
                id=ex["task_id"],
                context=ex["prompt"] + ex["buggy_solution"],
                query=self._query,
                reference=ex["prompt"] + ex["canonical_solution"],
                meta={
                    "entry_point": ex["entry_point"],
                    "test_code": ex["test"],
                    "language": self.language,
                    "canonical_solution": ex["canonical_solution"],
                },
            )

    def __len__(self) -> int:
        return len(self._load())
