"""Task and Sample abstractions.

A ``Task`` defines how to load evaluation data and presents it as a sequence
of ``Sample`` objects. The framework is task-agnostic: it never reads the
``context``, ``query``, or ``reference`` fields — those are passed through to
the ``CompressionMethod`` and, after generation, to whatever scoring logic the
application layer supplies.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Iterator


@dataclass
class Sample:
    """A single evaluation instance.

    Attributes
    ----------
    id:
        A unique string identifier (e.g. ``"HumanEvalFix/Python/0"`` or a
        RunBugRun submission UUID). The ``Runner`` carries this into every
        output record so results can be joined back to the source dataset.
    context:
        The raw context string to be compressed (a document, code snippet,
        passage, etc.). Passed verbatim to ``CompressionMethod.compress``.
    query:
        The task query or instruction (e.g. "Fix the buggy function."). Passed
        verbatim to ``CompressionMethod.generate``.
    reference:
        The ground-truth answer used for scoring (canonical solution, expected
        output, reference answer, etc.). Not seen by the method during
        generation; used by the application's scoring logic after the run.
    meta:
        Hierarchical axis values and any other per-sample metadata the
        application layer or framework may use for stratification.  Conventional
        keys include ``problem_id``, ``language``, ``submission_id``, and
        ``input_size_bin``.  The framework records this dict in every output
        record unchanged.
    """

    id: str
    context: str
    query: str
    reference: str
    meta: dict = field(default_factory=dict)


class Task(ABC):
    """Abstract base class for an evaluation task.

    A ``Task`` is responsible for one thing: yielding ``Sample`` objects from
    whatever upstream data source the task is built on.  Everything else (test
    execution, output extraction, scoring) lives in the application layer.

    Subclasses must implement ``__iter__`` and should set ``name``,
    ``hierarchical_axes``, and ``default_iid_on`` as class-level attributes so
    that ``make_eval_set`` can surface them to callers.
    """

    #: Human-readable task name used in result records and error messages.
    name: str = "unnamed_task"

    #: Hierarchical axes present in ``Sample.meta`` for this task.  Callers
    #: must pass ``iid_on`` explicitly to ``make_eval_set``; this attribute
    #: exists only so the framework can raise a helpful error when ``iid_on``
    #: is omitted on a dataset that has known axes.
    hierarchical_axes: list[str] = []

    @abstractmethod
    def __iter__(self) -> Iterator[Sample]:
        """Yield ``Sample`` objects one at a time."""
        raise NotImplementedError

    def __len__(self) -> int:
        """Number of samples.  Override if the count is known up-front."""
        raise TypeError(f"{type(self).__name__} does not support len()")

    def __repr__(self) -> str:  # pragma: no cover
        return f"{type(self).__name__}(name={self.name!r})"
