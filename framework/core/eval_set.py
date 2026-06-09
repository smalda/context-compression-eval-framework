"""EvalSet construction with declarative stratification.

The entry point is ``make_eval_set``. It enforces an explicit ``iid_on``
declaration so that downstream statistics are computed on the correct
independence axis. Passing ``iid_on=None`` when the task declares hierarchical
axes raises ``IIDStratificationNotSpecified`` rather than silently defaulting
to row-shuffled splits (which would give optimistically narrow confidence
intervals).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .task import Task, Sample


class IIDStratificationNotSpecified(ValueError):
    """Raised when ``make_eval_set`` is called without an explicit ``iid_on``.

    The exception carries ``detected_axes`` so the caller can see which axes
    are available and choose one explicitly.
    """

    def __init__(self, detected_axes: list[str]) -> None:
        axes_str = ", ".join(repr(a) for a in detected_axes)
        super().__init__(
            f"iid_on must be specified explicitly for this task. "
            f"Detected hierarchical axes: [{axes_str}]. "
            f"Pass iid_on=[] to use row-shuffled splits, or pass a subset of "
            f"the detected axes to stratify on (e.g. iid_on=['problem_id'])."
        )
        self.detected_axes = detected_axes


@dataclass
class PromptFormat:
    """The prompt scaffold applied to every sample in an eval set.

    Two ``make_eval_set`` calls on the same task but with different
    ``PromptFormat`` values produce two distinct ``EvalSet`` objects answering
    different questions.  ``Runner.compare`` refuses to compare results
    produced under different ``PromptFormat`` values.

    Attributes
    ----------
    chat_template:
        The chat-template string or identifier (e.g. ``"llama3_instruct"`` or
        the full Jinja2 template text).
    system_prompt:
        Optional system message inserted before the user turn. Empty string
        means no system prompt.
    scaffolding:
        Task-specific framing injected around the context and query (e.g.
        the exact prefix/suffix wording that encloses the buggy code).
    """

    chat_template: str
    system_prompt: str = ""
    scaffolding: str = ""


@dataclass
class EvalSet:
    """An immutable, fully-declared evaluation set.

    Produced by ``make_eval_set``; consumed by ``Runner.run``.  Every
    downstream result record carries the declarations stored here.

    Attributes
    ----------
    samples:
        The ordered list of ``Sample`` objects in evaluation order.
    metadata:
        Declarations: ``iid_on``, ``prompt_format`` (as a dict), and
        ``architecture_strata``.  Written verbatim into every Runner output
        record so results are self-describing.
    """

    samples: list[Sample]
    metadata: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.samples)

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"EvalSet(n={len(self.samples)}, "
            f"iid_on={self.metadata.get('iid_on')!r})"
        )


def make_eval_set(
    dataset: Task,
    train_set: Task | None,
    iid_on: list[str],
    prompt_format: PromptFormat,
    architecture_strata: list[str] | None = None,
) -> EvalSet:
    """Build an ``EvalSet`` from a ``Task`` with explicit stratification.

    Parameters
    ----------
    dataset:
        The ``Task`` whose samples form the evaluation set.
    train_set:
        If provided, any sample whose ``meta[axis]`` value (for every axis in
        ``iid_on``) appears in the training set is excluded from the eval set.
        This enforces the disjoint-split guarantee for in-distribution evals.
        Pass ``None`` when no training-set contamination check is needed.
    iid_on:
        The meta axes on which independence is asserted between eval samples.
        Must be provided explicitly (see ``IIDStratificationNotSpecified``).
        ``iid_on=[]`` is allowed and means row-shuffled / no clustering axis,
        but must still be passed explicitly.
    prompt_format:
        The prompt scaffold applied uniformly to every sample in this set.
    architecture_strata:
        Input-property axes (e.g. ``["truncation_status", "input_size_bin"]``)
        over which per-stratum metrics are reported when the method also
        declares them.  Defaults to ``[]``.

    Returns
    -------
    EvalSet
        A fully-declared eval set ready for ``Runner.run``.

    Raises
    ------
    IIDStratificationNotSpecified
        If ``iid_on`` is ``None`` and the task declares ``hierarchical_axes``.
    """
    if architecture_strata is None:
        architecture_strata = []

    if iid_on is None:
        if dataset.hierarchical_axes:
            raise IIDStratificationNotSpecified(dataset.hierarchical_axes)
        iid_on = []

    samples = list(dataset)

    if train_set is not None and iid_on:
        train_values: dict[str, set] = {axis: set() for axis in iid_on}
        for s in train_set:
            for axis in iid_on:
                val = s.meta.get(axis)
                if val is not None:
                    train_values[axis].add(val)

        def _in_train(sample: Sample) -> bool:
            for axis in iid_on:
                val = sample.meta.get(axis)
                if val is not None and val in train_values[axis]:
                    return True
            return False

        samples = [s for s in samples if not _in_train(s)]

    metadata: dict[str, Any] = {
        "iid_on": iid_on,
        "prompt_format": {
            "chat_template": prompt_format.chat_template,
            "system_prompt": prompt_format.system_prompt,
            "scaffolding": prompt_format.scaffolding,
        },
        "architecture_strata": architecture_strata,
        "n_original": len(list(dataset)),
        "n_after_split": len(samples),
    }

    return EvalSet(samples=samples, metadata=metadata)
