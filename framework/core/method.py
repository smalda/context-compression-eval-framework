"""The CompressionMethod interface.

A ``CompressionMethod`` is the unit a third party implements to plug their own
compression approach into the evaluation environment. It exposes exactly two
operations:

  - ``compress(context)``  : turn a raw context string into a
    ``CompressedContext`` (an opaque payload plus metadata).
  - ``generate(compressed, query, gen_kwargs)`` : condition a decoder on the
    compressed context and a query, returning the generated text and a
    telemetry dict.

Both signatures are deliberately generic. The framework never inspects the
payload: it may be a soft-prompt embedding tensor (for learned / latent
compression) or a plain string (for truncation and other hard methods). No
argument is task-specific; there is no "buggy input" parameter and no
task-specific structure on this interface. Task-specific behaviour lives in
``Task`` implementations and in the application layer.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class CompressedContext:
    """The output of ``CompressionMethod.compress``.

    Attributes
    ----------
    payload:
        The opaque compressed representation. The framework treats this as a
        black box. It can be a soft-prompt embedding tensor (e.g. a
        ``torch.Tensor`` of memory-token embeddings) for latent compression,
        or a plain ``str`` for truncation / hard-extractive methods. Only the
        owning ``CompressionMethod`` is expected to interpret it.
    meta:
        Free-form metadata recorded alongside the payload. By convention this
        carries the properties the framework may stratify on (for example
        ``input_tokens``, ``compressed_tokens``, ``compression_ratio``,
        ``truncation_status``), but the framework imposes no required keys.
    """

    payload: Any
    meta: dict = field(default_factory=dict)


class CompressionMethod(ABC):
    """Abstract base class for any context-compression method.

    Implementers subclass this and provide ``compress`` and ``generate``. The
    optional ``name`` and ``declared_strata`` hooks let the ``Runner`` label
    records and decide which architecture strata the method can be reported on.
    """

    #: Human-readable identifier used to label result records. Subclasses
    #: should override this (or set it in ``__init__``).
    name: str = "unnamed_method"

    @abstractmethod
    def compress(self, context: str) -> CompressedContext:
        """Compress a raw context string into a ``CompressedContext``.

        Parameters
        ----------
        context:
            The raw context to compress (for instance a document, a passage,
            or — in the bug-fix application — a source-code blob). The method
            must not assume any task-specific structure in this string.
        """
        raise NotImplementedError

    @abstractmethod
    def generate(
        self,
        compressed: CompressedContext,
        query: str,
        gen_kwargs: dict,
    ) -> tuple[str, dict]:
        """Generate an answer conditioned on the compressed context.

        Parameters
        ----------
        compressed:
            The output of a previous ``compress`` call.
        query:
            The task query / instruction to condition generation on.
        gen_kwargs:
            Decoding hyperparameters (``max_new_tokens``, ``do_sample``,
            temperature, etc.). The framework passes these through unchanged so
            that every method decodes under the same settings.

        Returns
        -------
        tuple[str, dict]
            ``(output_text, telemetry)``. ``telemetry`` is a free-form dict the
            ``Runner`` merges into each result record (latency, token counts,
            peak VRAM, and any method-specific diagnostics).
        """
        raise NotImplementedError

    def declared_strata(self) -> list[str]:
        """Architecture-stratum axes this method can be reported on.

        The ``Runner`` cross-references this list with the eval set's
        ``architecture_strata`` declaration: a stratum is reported only when it
        is declared on *both* sides. Methods whose ``CompressedContext.meta``
        carries the matching key should list it here. Default: none.
        """
        return []

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{type(self).__name__}(name={self.name!r})"
