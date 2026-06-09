"""Method-agnostic computational efficiency measurement.

Provides a single function ``measure_efficiency`` that wraps any callable
(typically one call to ``CompressionMethod.compress`` + ``generate``) in a
warmup + timed loop and records latency and peak VRAM.

Usage
-----
::

    from framework.efficiency.measurement import measure_efficiency

    result = measure_efficiency(
        fn=lambda: method.compress(context),
        n_warmup=2,
        n_measured=18,
    )
    print(result["latency_s"]["mean"], result["peak_vram_gb"])
"""

from __future__ import annotations

import time
from typing import Any, Callable


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = max(0, min(len(s) - 1, int(p / 100 * len(s))))
    return s[idx]


def _try_reset_peak_memory() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass


def _try_peak_memory_gb() -> float:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / (1024 ** 3)
    except ImportError:
        pass
    return 0.0


def _try_synchronize() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


EfficiencyReport = dict  # {n_measured, latency_s, peak_vram_gb}


def measure_efficiency(
    fn: Callable[[], Any],
    n_warmup: int = 2,
    n_measured: int = 18,
) -> dict[str, Any]:
    """Measure latency and peak VRAM for a callable.

    Parameters
    ----------
    fn:
        Zero-argument callable to benchmark.  Typically a lambda that calls
        ``method.compress(context)`` or a combined compress+generate step.
    n_warmup:
        Number of calls to discard before timing begins (GPU JIT warm-up).
    n_measured:
        Number of timed calls.

    Returns
    -------
    dict
        Keys: ``latency_s`` (``{"mean", "p50", "p95"}``),
        ``peak_vram_gb`` (float, 0.0 on CPU), ``n_measured`` (int).
    """
    for _ in range(n_warmup):
        fn()

    _try_reset_peak_memory()
    latencies: list[float] = []

    for _ in range(n_measured):
        _try_synchronize()
        t0 = time.perf_counter()
        fn()
        _try_synchronize()
        latencies.append(time.perf_counter() - t0)

    peak_vram = _try_peak_memory_gb()

    return {
        "n_measured": len(latencies),
        "latency_s": {
            "mean": sum(latencies) / max(1, len(latencies)),
            "p50": _percentile(latencies, 50),
            "p95": _percentile(latencies, 95),
        },
        "peak_vram_gb": peak_vram,
    }
