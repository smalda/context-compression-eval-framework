"""Open-domain QA task (NQ, TriviaQA, HotpotQA, 2WikiMultihopQA).

Presents retrieved-passage + question pairs as ``Sample`` objects. Used for
the QA reproduction experiment (reproducing the original PCC paper's F1/EM
baselines under the framework's unified runner).

Hierarchical axes: none within a single dataset (each question is independent).
For multi-dataset runs, ``dataset`` can be used as a stratum axis.

Usage
-----
::

    from applications.tasks.qa.task import QATask

    task = QATask(dataset_name="nq_open", split="validation", n_passages=1)
    eval_set = make_eval_set(task, train_set=None, iid_on=[], prompt_format=pf)
"""

from __future__ import annotations

from typing import Iterator

from framework.core.task import Task, Sample

_HF_DATASET_MAP = {
    "nq_open": ("nq_open", None),
    "trivia_qa": ("trivia_qa", "rc"),
    "hotpot_qa": ("hotpot_qa", "distractor"),
    "2wikimultihop_qa": ("2wikimultihop_qa", None),
}


class QATask(Task):
    """Open-domain QA task over a HuggingFace dataset.

    Parameters
    ----------
    dataset_name:
        One of ``"nq_open"``, ``"trivia_qa"``, ``"hotpot_qa"``,
        ``"2wikimultihop_qa"``.
    split:
        HF dataset split (typically ``"validation"``).
    n_passages:
        Number of retrieved passages to concatenate as context. Currently 1
        (first passage only); increase for multi-hop settings.
    max_samples:
        Cap on the number of samples (for fast reproduction runs).
    """

    name = "qa"
    hierarchical_axes = ["dataset"]

    def __init__(
        self,
        dataset_name: str = "nq_open",
        split: str = "validation",
        n_passages: int = 1,
        max_samples: int | None = None,
    ) -> None:
        self._dataset_name = dataset_name
        self._split = split
        self._n_passages = n_passages
        self._max_samples = max_samples
        self._data: list | None = None
        self.name = f"qa_{dataset_name}"

    def _load(self) -> list:
        if self._data is not None:
            return self._data
        from datasets import load_dataset

        hf_name, hf_config = _HF_DATASET_MAP.get(self._dataset_name, (self._dataset_name, None))
        if hf_config:
            ds = load_dataset(hf_name, hf_config, split=self._split)
        else:
            ds = load_dataset(hf_name, split=self._split)

        data = list(ds)
        if self._max_samples is not None:
            data = data[: self._max_samples]
        self._data = data
        return self._data

    def __iter__(self) -> Iterator[Sample]:
        for i, row in enumerate(self._load()):
            question = row.get("question", row.get("query", ""))
            context = self._extract_context(row)
            answers = row.get("answers", {})
            if isinstance(answers, dict):
                reference = "; ".join(answers.get("text", []))
            elif isinstance(answers, list):
                reference = "; ".join(str(a) for a in answers)
            else:
                reference = str(answers)

            yield Sample(
                id=row.get("id", str(i)),
                context=context,
                query=question,
                reference=reference,
                meta={
                    "dataset": self._dataset_name,
                    "split": self._split,
                },
            )

    def _extract_context(self, row: dict) -> str:
        if "context" in row:
            ctx = row["context"]
            if isinstance(ctx, dict):
                sents = ctx.get("sentences", ctx.get("passages", []))
                if sents and isinstance(sents[0], list):
                    return " ".join(sents[0][: self._n_passages])
                return " ".join(str(s) for s in sents[: self._n_passages])
            return str(ctx)
        if "passage" in row:
            return row["passage"]
        return ""

    def __len__(self) -> int:
        return len(self._load())
