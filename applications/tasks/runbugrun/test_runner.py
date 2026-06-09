"""In-process Python test runner for RunBugRun.

Executes RunBugRun tests using stdin/stdout comparison. Each test case has an
``input`` string (fed to stdin) and an ``output`` string (expected stdout).

Tests are capped at ``max_tests`` per sample for speed; 10 tests provide a
signal-equivalent estimate to the full test suite.
"""

from __future__ import annotations

import io
import signal
import sys
from contextlib import redirect_stderr, redirect_stdout


class _Timeout(Exception):
    pass


def _normalize(s: str | None) -> str | None:
    if s is None:
        return None
    return "\n".join(line.rstrip() for line in s.split("\n")).strip()


def run_one_test(
    code: str,
    test_input: str,
    timeout: int = 2,
) -> tuple[str | None, str | None]:
    """Run Python code with the given stdin, return (stdout, error_or_None)."""
    namespace: dict = {"__name__": "__main__"}

    def handler(signum, frame):
        raise _Timeout()

    old_handler = signal.signal(signal.SIGALRM, handler)
    signal.alarm(timeout)
    old_stdin = sys.stdin
    sys.stdin = io.StringIO(test_input)
    out = io.StringIO()
    err = io.StringIO()
    try:
        with redirect_stdout(out), redirect_stderr(err):
            exec(code, namespace)
        return out.getvalue(), None
    except SystemExit:
        return out.getvalue(), None
    except _Timeout:
        return None, "timeout"
    except Exception as e:
        return None, f"{type(e).__name__}: {str(e)[:120]}"
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)
        sys.stdin = old_stdin


def run_pass_at_1(
    code: str,
    tests: list[dict],
    max_tests: int = 10,
    timeout: int = 2,
) -> tuple[bool, str]:
    """Run all test cases and return (passed, reason).

    Parameters
    ----------
    code:
        The extracted Python source to execute.
    tests:
        List of ``{"input": str, "output": str}`` test cases.
    max_tests:
        Cap on the number of tests to run per sample.
    timeout:
        Per-test SIGALRM timeout in seconds.

    Returns
    -------
    tuple[bool, str]
        ``(passed, reason)``.  ``reason`` is ``"ok"`` on success, or the
        first failing test's error string.
    """
    if not code or not code.strip():
        return False, "empty_code"
    if not tests:
        return False, "no_tests"

    for t in tests[:max_tests]:
        out, err = run_one_test(code, t.get("input", ""), timeout=timeout)
        if err is not None:
            return False, err
        if _normalize(out) != _normalize(t.get("output", "")):
            return False, "output_mismatch"

    return True, "ok"


def extract_code(raw: str) -> str:
    """Extract the code portion from a model output (up to the closing fence)."""
    end = raw.find("```")
    return raw[:end].rstrip() if end >= 0 else raw.rstrip()
