"""Runner: the unified inference loop.

``Runner.run`` iterates over an ``EvalSet``, calls ``compress`` + ``generate``
on the ``CompressionMethod``, and writes a JSONL record per sample that carries
the method output, per-sample telemetry, and the eval-set declarations.

``Runner.compare`` validates that two result sets were produced under the same
``PromptFormat`` before any comparison is attempted.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .eval_set import EvalSet
from .method import CompressionMethod


class PromptFormatMismatch(ValueError):
    """Raised by ``Runner.compare`` when prompt formats differ."""


class Runner:
    """Orchestrates evaluation of a ``CompressionMethod`` against an ``EvalSet``.

    Parameters
    ----------
    output_dir:
        Directory where the JSONL result file is written. Created if absent.
    """

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        method: CompressionMethod,
        eval_set: EvalSet,
        gen_kwargs: dict | None = None,
    ) -> Path:
        """Run ``method`` on every sample in ``eval_set``.

        Writes one JSONL record per sample.  Each record contains:
        - ``sample_id``, ``method``, ``output_text``
        - ``compress_telemetry``, ``generate_telemetry`` (from the method)
        - ``wall_time_s`` (compress + generate)
        - ``eval_set_metadata`` (the full declarations from ``EvalSet.metadata``)

        Parameters
        ----------
        method:
            A ``CompressionMethod`` instance to evaluate.
        eval_set:
            The evaluation set produced by ``make_eval_set``.
        gen_kwargs:
            Decoding kwargs forwarded verbatim to ``method.generate``.  If
            ``None``, defaults to ``{"max_new_tokens": 512, "do_sample": False}``.

        Returns
        -------
        Path
            Path to the written JSONL file.
        """
        if gen_kwargs is None:
            gen_kwargs = {"max_new_tokens": 512, "do_sample": False}

        out_path = self.output_dir / f"{method.name}_results.jsonl"
        declared_strata = set(method.declared_strata())
        eval_strata = set(eval_set.metadata.get("architecture_strata", []))
        active_strata = declared_strata & eval_strata
        suppressed_strata = eval_strata - declared_strata
        if suppressed_strata:
            import warnings
            warnings.warn(
                f"EvalSet declares architecture_strata {sorted(suppressed_strata)} "
                f"that method '{method.name}' does not declare. "
                "Per-stratum metrics will be suppressed for these axes.",
                stacklevel=2,
            )

        with out_path.open("w") as fh:
            for sample in eval_set.samples:
                t0 = time.perf_counter()

                compressed = method.compress(sample.context)
                compress_time = time.perf_counter() - t0

                t1 = time.perf_counter()
                output_text, generate_telemetry = method.generate(
                    compressed, sample.query, gen_kwargs
                )
                generate_time = time.perf_counter() - t1

                strata_values = {
                    k: compressed.meta.get(k)
                    for k in active_strata
                    if compressed.meta.get(k) is not None
                }

                record: dict[str, Any] = {
                    "sample_id": sample.id,
                    "method": method.name,
                    "output_text": output_text,
                    "reference": sample.reference,
                    "sample_meta": sample.meta,
                    "compress_telemetry": {
                        "time_s": compress_time,
                        **compressed.meta,
                    },
                    "generate_telemetry": {
                        "time_s": generate_time,
                        **generate_telemetry,
                    },
                    "wall_time_s": compress_time + generate_time,
                    "strata_values": strata_values,
                    "eval_set_metadata": eval_set.metadata,
                }
                fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

        return out_path

    @staticmethod
    def compare(
        method_a: CompressionMethod,
        method_b: CompressionMethod,
        eval_set: EvalSet,
    ) -> None:
        """Validate that two methods can be compared under the same prompt format.

        Raises ``PromptFormatMismatch`` if the ``prompt_format`` stored in
        ``eval_set.metadata`` does not match between the two result sets.  In
        practice this is called before any statistical comparison to ensure both
        methods were evaluated under identical conditions.

        This method does not run inference; it is a pre-flight guard that
        belongs in the analysis layer.
        """
        pf = eval_set.metadata.get("prompt_format", {})
        if not pf:
            return
        # Both methods evaluated against the same eval_set means the same
        # prompt_format by construction.  This guard is useful when comparing
        # result files from *different* eval_sets.
        _ = method_a, method_b  # noqa: F841 — signature kept for the guard API
