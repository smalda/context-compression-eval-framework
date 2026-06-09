"""In-process Python test runner for HumanEvalFix.

Executes the HumanEvalFix test suite (``check(entry_point)`` pattern) inside
the current process using ``exec``, with a per-test SIGALRM timeout.
"""

from __future__ import annotations

import signal


class _Timeout(Exception):
    pass


def run_humanevalfix_test(
    extracted_code: str | None,
    test_code: str,
    entry_point: str,
    timeout: int = 10,
) -> tuple[bool, str]:
    """Execute the HumanEvalFix test suite for one sample.

    Parameters
    ----------
    extracted_code:
        The extracted function body returned by ``extraction.extract_function``.
        If ``None`` or empty, returns ``(False, "no_extraction")``.
    test_code:
        The ``check(entry_point)``-style test code from the HumanEvalFix sample.
    entry_point:
        The function name under test.
    timeout:
        Seconds before SIGALRM fires (default 10s).

    Returns
    -------
    tuple[bool, str]
        ``(passed, reason)``. ``reason`` is ``"ok"`` on pass, ``"timeout"``,
        or the exception class + message on failure.
    """
    if not extracted_code:
        return False, "no_extraction"

    program = extracted_code + "\n\n" + test_code + "\n" + f"check({entry_point})\n"
    namespace: dict = {"__name__": "__main__"}

    def handler(signum, frame):
        raise _Timeout()

    old_handler = signal.signal(signal.SIGALRM, handler)
    signal.alarm(timeout)
    try:
        exec(program, namespace)
        return True, "ok"
    except _Timeout:
        return False, "timeout"
    except Exception as e:
        return False, f"{type(e).__name__}: {str(e)[:120]}"
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)
