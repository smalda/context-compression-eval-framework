"""Minimal example: a FineWeb-style prose reconstruction Task.

Shows how to subclass ``Task`` to yield ``Sample`` objects from an in-memory
list.  Replace the hard-coded data with a real dataset load for production use.

Run this example::

    python -m framework.examples.minimal_task
"""

from __future__ import annotations

from framework.core.task import Task, Sample


class TinyProseTask(Task):
    """A toy task: compress a passage and regenerate its first sentence."""

    name = "tiny_prose"
    hierarchical_axes = []  # no clustering axis — row-shuffled splits are fine

    _DATA = [
        {
            "id": "prose/0",
            "context": (
                "The transformer architecture introduced the self-attention mechanism "
                "that fundamentally changed natural language processing. "
                "Before transformers, recurrent networks were the dominant approach."
            ),
            "query": "Reproduce the first sentence of the passage.",
            "reference": (
                "The transformer architecture introduced the self-attention mechanism "
                "that fundamentally changed natural language processing."
            ),
        },
        {
            "id": "prose/1",
            "context": (
                "Retrieval-augmented generation grounds language model outputs in "
                "retrieved documents, reducing hallucination. "
                "The retrieval step selects the most relevant passages from a corpus."
            ),
            "query": "Reproduce the first sentence of the passage.",
            "reference": (
                "Retrieval-augmented generation grounds language model outputs in "
                "retrieved documents, reducing hallucination."
            ),
        },
    ]

    def __iter__(self):
        for row in self._DATA:
            yield Sample(
                id=row["id"],
                context=row["context"],
                query=row["query"],
                reference=row["reference"],
            )

    def __len__(self) -> int:
        return len(self._DATA)


if __name__ == "__main__":
    from framework.core.eval_set import make_eval_set, PromptFormat

    task = TinyProseTask()
    pf = PromptFormat(chat_template="raw", system_prompt="", scaffolding="")
    eval_set = make_eval_set(task, train_set=None, iid_on=[], prompt_format=pf)

    print(f"EvalSet: {eval_set}")
    for s in eval_set.samples:
        print(f"  {s.id}: context[:40]={s.context[:40]!r}")
