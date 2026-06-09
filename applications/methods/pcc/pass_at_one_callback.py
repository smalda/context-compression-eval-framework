"""TrainerCallback: pass@1 evaluation on a fixed Python val subset during SFT.

Fires every ``every_n_steps`` steps, runs inference on the Python rows of the
validation set, and logs pass@1 to stdout and to a JSONL file in the checkpoint
directory.

This callback is what drove checkpoint selection during Stage-2 SFT:
  - Original procedure: best checkpoint at step 3100 (15.2% HumanEvalFix pass@1).
  - Clean-val procedure: best checkpoint at step 2900 (18.3% HumanEvalFix pass@1).
"""

from __future__ import annotations

import io
import json
import signal
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import torch
from transformers import TrainerCallback

# Per-language prompt (must match preprocessing in data_prep/prepare_runbugrun.py)
_LANG_LABELS = {
    "c": ("C", "c"), "cpp": ("C++", "cpp"), "python": ("Python", "python"),
    "java": ("Java", "java"), "ruby": ("Ruby", "ruby"),
    "javascript": ("JavaScript", "javascript"), "go": ("Go", "go"),
    "php": ("PHP", "php"),
}


def _make_prompt(language: str) -> str:
    label, md = _LANG_LABELS.get(language, (language, language.lower()))
    return (
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
        f"Here is the corrected {label} function:\n\n```{md}\n"
    )


def _extract_code(raw: str) -> str:
    end = raw.find("```")
    return raw[:end].rstrip() if end >= 0 else raw.rstrip()


class _Timeout(Exception):
    pass


def _run_python_test(code: str, test_input: str, timeout: int = 2):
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


def _normalize(s: str | None) -> str | None:
    if s is None:
        return None
    return "\n".join(line.rstrip() for line in s.split("\n")).strip()


def _run_pass_at_1(code: str, tests: list, max_tests: int = 10, timeout: int = 2) -> tuple[bool, str]:
    if not code or not code.strip():
        return False, "empty_code"
    if not tests:
        return False, "no_tests"
    for t in tests[:max_tests]:
        out, err = _run_python_test(code, t.get("input", ""), timeout=timeout)
        if err is not None:
            return False, err
        if _normalize(out) != _normalize(t.get("output", "")):
            return False, "output_mismatch"
    return True, "ok"


class PassAtOneCallback(TrainerCallback):
    """Compute pass@1 on a fixed Python eval subset at regular training intervals."""

    def __init__(
        self,
        eval_dataset,
        every_n_steps: int = 500,
        max_new_token: int = 300,
        max_python_samples: int = 200,
        max_tests_per_problem: int = 10,
        per_test_timeout: int = 2,
        tests_file: str | None = None,
    ) -> None:
        self.eval_dataset = eval_dataset
        self.every_n_steps = every_n_steps
        self.max_new_token = max_new_token
        self.max_tests_per_problem = max_tests_per_problem
        self.per_test_timeout = per_test_timeout
        self._tests_file = tests_file
        self._tests_by_problem: dict | None = None

        py_rows = [i for i, lang in enumerate(eval_dataset["language"]) if lang == "python"]
        self.python_rows = py_rows[:max_python_samples]
        print(
            f"[PassAtOneCallback] {len(self.python_rows)} Python rows, "
            f"eval every {every_n_steps} steps",
            flush=True,
        )

    def _load_tests(self) -> None:
        if self._tests_file is None:
            raise RuntimeError(
                "PassAtOneCallback requires tests_file to be set. "
                "Pass the path to tests_by_problem.json."
            )
        with open(self._tests_file) as f:
            self._tests_by_problem = json.load(f)

    def on_step_end(self, args, state, control, **kwargs):
        step = state.global_step
        if step == 0 or step % self.every_n_steps != 0:
            return

        model = kwargs.get("model")
        if model is None:
            return

        if self._tests_by_problem is None:
            self._load_tests()

        t0 = time.time()
        n_total = n_passed = n_extracted = 0
        per_reason: dict[str, int] = {}
        prompt = _make_prompt("python")

        was_training = model.training
        model.eval()
        try:
            for i in self.python_rows:
                ex = self.eval_dataset[i]
                pid = ex["problem_id"]
                tests = self._tests_by_problem.get(pid, [])
                if not tests:
                    per_reason["no_tests"] = per_reason.get("no_tests", 0) + 1
                    n_total += 1
                    continue

                ids = ex["compress_ids"]
                try:
                    with torch.no_grad():
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            raw = model.generate(ids, prompt, max_new_token=self.max_new_token)
                except Exception as e:
                    per_reason["generate_error"] = per_reason.get("generate_error", 0) + 1
                    n_total += 1
                    continue

                code = _extract_code(raw)
                if code:
                    n_extracted += 1

                passed, reason = _run_pass_at_1(
                    code, tests,
                    max_tests=self.max_tests_per_problem,
                    timeout=self.per_test_timeout,
                )
                if passed:
                    n_passed += 1
                else:
                    per_reason[reason] = per_reason.get(reason, 0) + 1
                n_total += 1
        finally:
            if was_training:
                model.train()

        elapsed = time.time() - t0
        pass_1 = n_passed / n_total if n_total > 0 else 0.0
        top_reasons = ", ".join(f"{r}={c}" for r, c in sorted(per_reason.items(), key=lambda x: -x[1])[:3])
        print(
            f"[PassAtOneCallback] step={step} python_pass@1={pass_1:.3f} "
            f"({n_passed}/{n_total}) elapsed={elapsed:.1f}s reasons={{{top_reasons}}}",
            flush=True,
        )

        log_path = Path(args.output_dir) / "pass_at_one_log.jsonl"
        with log_path.open("a") as f:
            f.write(json.dumps({
                "step": step,
                "python_pass_1": pass_1,
                "n_passed": n_passed,
                "n_total": n_total,
                "extract_rate": n_extracted / n_total if n_total > 0 else 0.0,
                "elapsed_s": elapsed,
                "reasons": per_reason,
            }) + "\n")
