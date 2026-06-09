"""Contamination probe primitive.

The probe measures whether a model's pass rate changes when the "target
signal" is stripped from the context — for example, removing the buggy
function body from a code-repair prompt to test whether the model already
knows the canonical solution.

The framework does not know what the "target signal" is; the application
layer supplies a ``signal_stripper`` callback.  This makes the probe
task-agnostic: the same primitive measures memorization for code tasks,
QA tasks, and prose tasks by swapping the stripper.

Usage
-----
::

    from framework.probes.contamination import contamination_probe

    def strip_buggy_body(context: str) -> str:
        # Return signature + docstring only (remove the buggy body).
        ...

    result = contamination_probe(method, eval_set, strip_buggy_body)
    print(result["pass_rate_stripped"], result["pass_rate_full"])
"""

from __future__ import annotations

from typing import Callable

from ..core.eval_set import EvalSet
from ..core.method import CompressionMethod
from ..core.task import Sample


ContaminationReport = dict  # {n_samples, n_passed_full, n_passed_stripped, pass_rate_full, pass_rate_stripped, per_sample}


def contamination_probe(
    method: CompressionMethod,
    eval_set: EvalSet,
    signal_stripper: Callable[[str], str],
    score_fn: Callable[[str, Sample], bool],
    gen_kwargs: dict | None = None,
) -> dict:
    """Run a contamination probe by stripping the target signal and measuring pass rate.

    Parameters
    ----------
    method:
        The ``CompressionMethod`` to probe.
    eval_set:
        The evaluation set.  Each sample's ``context`` is fed through
        ``signal_stripper`` to produce the stripped context.
    signal_stripper:
        A callable ``(context: str) -> str`` that removes the target signal
        from the context.  The framework never inspects the signal itself; the
        application supplies this callback.
    score_fn:
        A callable ``(output_text: str, sample: Sample) -> bool`` that returns
        ``True`` if the output passes the task's test.
    gen_kwargs:
        Decoding kwargs forwarded to ``method.generate``.

    Returns
    -------
    dict
        ``{"pass_rate_full", "pass_rate_stripped", "n_samples",
        "n_passed_full", "n_passed_stripped", "per_sample"}``.
    """
    if gen_kwargs is None:
        gen_kwargs = {"max_new_tokens": 512, "do_sample": False}

    n_passed_full = 0
    n_passed_stripped = 0
    per_sample = []

    for sample in eval_set.samples:
        # Full context
        compressed_full = method.compress(sample.context)
        output_full, _ = method.generate(compressed_full, sample.query, gen_kwargs)
        passed_full = score_fn(output_full, sample)

        # Stripped context
        stripped_context = signal_stripper(sample.context)
        compressed_stripped = method.compress(stripped_context)
        output_stripped, _ = method.generate(
            compressed_stripped, sample.query, gen_kwargs
        )
        passed_stripped = score_fn(output_stripped, sample)

        if passed_full:
            n_passed_full += 1
        if passed_stripped:
            n_passed_stripped += 1

        per_sample.append({
            "sample_id": sample.id,
            "passed_full": passed_full,
            "passed_stripped": passed_stripped,
        })

    n = len(eval_set.samples)
    return {
        "n_samples": n,
        "n_passed_full": n_passed_full,
        "n_passed_stripped": n_passed_stripped,
        "pass_rate_full": n_passed_full / n if n > 0 else 0.0,
        "pass_rate_stripped": n_passed_stripped / n if n > 0 else 0.0,
        "per_sample": per_sample,
    }
