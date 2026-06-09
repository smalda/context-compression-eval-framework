"""Minimal example: a truncation-based CompressionMethod (~30 lines).

This file shows the complete interface a third party must implement to plug
their compression method into the framework.  Copy it, rename the class, and
replace the ``compress`` / ``generate`` bodies with your own logic.

Run this example::

    python -m framework.examples.minimal_method
"""

from __future__ import annotations

from framework.core.method import CompressionMethod, CompressedContext


class TruncateToNTokens(CompressionMethod):
    """Hard truncation: keep the first ``max_tokens`` whitespace-split tokens."""

    name = "truncate_to_n"

    def __init__(self, max_tokens: int = 128) -> None:
        self.max_tokens = max_tokens

    def compress(self, context: str) -> CompressedContext:
        tokens = context.split()
        truncated = " ".join(tokens[: self.max_tokens])
        return CompressedContext(
            payload=truncated,
            meta={
                "input_tokens": len(tokens),
                "compressed_tokens": min(len(tokens), self.max_tokens),
                "truncation_status": "truncated" if len(tokens) > self.max_tokens else "full",
            },
        )

    def generate(
        self,
        compressed: CompressedContext,
        query: str,
        gen_kwargs: dict,
    ) -> tuple[str, dict]:
        # In a real method this calls a decoder LLM.
        # Here we just echo the truncated context as a placeholder.
        output = f"[TruncateToNTokens demo] context={compressed.payload[:40]!r} query={query!r}"
        return output, {"demo": True}

    def declared_strata(self) -> list[str]:
        return ["truncation_status"]


if __name__ == "__main__":
    method = TruncateToNTokens(max_tokens=10)
    ctx = "The quick brown fox jumps over the lazy dog and then runs away into the forest"
    compressed = method.compress(ctx)
    output, telemetry = method.generate(compressed, "Summarize.", {})
    print("compressed.meta :", compressed.meta)
    print("output           :", output)
    print("telemetry        :", telemetry)
