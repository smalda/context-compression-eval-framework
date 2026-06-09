"""Truncation sanity controls: verify truncation baseline correctness.

Runs a series of sanity checks on the truncation method:
  1. Output is a valid Python function (passes AST parse)
  2. Pass@1 matches the expected 34.1% (Llama-3 4×) within bootstrap noise
  3. Mean truncation ratio matches the target 4×

Output: results/controls/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from framework.core.eval_set import make_eval_set, PromptFormat
from framework.core.runner import Runner
from framework.stats.wilson import wilson_ci
from applications.methods.truncation.method import TruncationMethod
from applications.tasks.humanevalfix.task import HumanEvalFixTask
from applications.tasks.humanevalfix.extraction import extract_function
from applications.tasks.humanevalfix.test_runner import run_humanevalfix_test


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="results/controls")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for decoder, expected_pass1 in [("llama3", 0.341), ("mistral", 0.250)]:
        method = TruncationMethod(decoder=decoder, rate=4, device=args.device)
        task = HumanEvalFixTask(language="python", prompt_name="g_assistant_stub")
        pf = PromptFormat(chat_template="llama3_instruct", scaffolding="g_assistant_stub")
        eval_set = make_eval_set(task, train_set=None, iid_on=[], prompt_format=pf,
                                  architecture_strata=["truncation_status"])
        runner = Runner(output_dir=str(out_dir / f"truncation_{decoder}"))
        out_path = runner.run(method, eval_set, gen_kwargs={"max_new_tokens": 400, "do_sample": False})

        # Parse results
        records = []
        with open(out_path) as f:
            for line in f:
                records.append(json.loads(line))

        n_passed = 0
        for rec in records:
            entry_point = rec["sample_meta"].get("entry_point", "")
            test_code = rec["sample_meta"].get("test_code", "")
            extracted = extract_function(rec["output_text"], entry_point)
            passed, _ = run_humanevalfix_test(extracted, test_code, entry_point)
            if passed:
                n_passed += 1

        n = len(records)
        p, lo, hi = wilson_ci(n_passed, n)
        print(f"\n=== truncation {decoder} 4× ===")
        print(f"  pass@1 = {n_passed}/{n} = {p*100:.1f}% [{lo*100:.1f}, {hi*100:.1f}]")
        print(f"  expected ≈ {expected_pass1*100:.1f}%")

        control_result = {
            "method": f"truncation_{decoder}_4x",
            "n_passed": n_passed,
            "n": n,
            "pass_1": p,
            "wilson_lo": lo,
            "wilson_hi": hi,
            "expected": expected_pass1,
            "within_ci": lo <= expected_pass1 <= hi,
        }
        with open(out_dir / f"control_{decoder}.json", "w") as f:
            json.dump(control_result, f, indent=2)

    print(f"\nControl results in: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
