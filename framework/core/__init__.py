"""Core abstractions: CompressionMethod, Task, EvalSet, Runner."""

from .method import CompressionMethod, CompressedContext
from .task import Task, Sample
from .eval_set import (
    PromptFormat,
    EvalSet,
    make_eval_set,
    IIDStratificationNotSpecified,
)
from .runner import Runner, PromptFormatMismatch

__all__ = [
    "CompressionMethod",
    "CompressedContext",
    "Task",
    "Sample",
    "PromptFormat",
    "EvalSet",
    "make_eval_set",
    "IIDStratificationNotSpecified",
    "Runner",
    "PromptFormatMismatch",
]
