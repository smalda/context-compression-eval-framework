"""Unified evaluation environment for context-compression methods.

A small library of task-agnostic, method-agnostic abstractions for evaluating
a context-compression method against any task under identical experimental
conditions. See ``framework/README.md`` for the interface contract and
``framework/examples/`` for hello-world implementations.
"""

__all__ = ["core", "stats", "efficiency", "probes", "examples"]
