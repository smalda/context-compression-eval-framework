"""FineWeb prose reconstruction task.

Used as the Stage-1 pretraining evaluation task: compress a prose passage and
ask the model to reproduce the first sentence. Also used for the prose
capability probe (does Stage-2 SFT degrade reconstruction of out-of-domain
prose?).

Hierarchical axes: none (each document is independent).

Usage
-----
::

    from applications.tasks.fineweb_prose.task import FineWebProseTask

    task = FineWebProseTask("data/fineweb_prose/eval_subset.jsonl")
    eval_set = make_eval_set(task, train_set=None, iid_on=[], prompt_format=pf)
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


class FineWebProseTask(Task):
    """Prose reconstruction task built from a FineWeb evaluation subset.

    Parameters
    ----------
    jsonl_path:
        Path to the JSONL file (each line: ``{"id": ..., "text": ..., "first_sentence": ...}``).
    prompt_name:
        Prompt template file name from ``prompts/``.
    """

    name = "fineweb_prose"
    hierarchical_axes = []

    def __init__(
        self,
        jsonl_path: str | Path,
        prompt_name: str = "reproduce_first_sentence",
    ) -> None:
        self._path = Path(jsonl_path)
        self._query = _load_prompt(prompt_name)
        self._data: list[dict] | None = None

    def _load(self) -> list[dict]:
        if self._data is not None:
            return self._data
        records = []
        with open(self._path) as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        self._data = records
        return self._data

    def __iter__(self) -> Iterator[Sample]:
        for i, row in enumerate(self._load()):
            yield Sample(
                id=row.get("id", str(i)),
                context=row["text"],
                query=self._query,
                reference=row.get("first_sentence", row["text"].split(".")[0]),
                meta={"source": row.get("url", ""), "language": "en"},
            )

    def __len__(self) -> int:
        return len(self._load())
