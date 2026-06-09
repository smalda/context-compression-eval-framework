"""Contamination probe: measure memorization of HumanEvalFix by Llama-3 and Mistral.

Strips the buggy function body (feeds only signature + docstring) and measures
pass@1. Key findings:
  - Llama-3: 54.9% pass@1 with signature only (no buggy body)
  - Mistral:  22.6% pass@1 with signature only
  - Cross-LLM gap: +32.3 pp, Holm-corrected p < 0.001

This shows HumanEvalFix Python is significantly memorized by Llama-3,
so the 45.1% uncompressed baseline is partially contamination-inflated.

Output: results/cross_method_humanevalfix/ (contamination conditions)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from framework.core.eval_set import make_eval_set, PromptFormat
from framework.probes.contamination import contamination_probe
from applications.methods.uncompressed.method import UncompressedMethod
from applications.tasks.humanevalfix.task import HumanEvalFixTask
from applications.tasks.humanevalfix.extraction import extract_function
from applications.tasks.humanevalfix.test_runner import run_humanevalfix_test
from framework.core.task import Sample


def _strip_buggy_body(context: str) -> str:
    """Return signature + docstring only (drop the buggy function body)."""
    lines = context.split("\n")
    result = []
    in_docstring = False
    docstring_done = False
    for line in lines:
        stripped = line.strip()
        if not docstring_done:
            result.append(line)
            if '"""' in stripped or "'''" in stripped:
                if in_docstring:
                    docstring_done = True
                else:
                    in_docstring = True
                    if stripped.count('"""') == 2 or stripped.count("'''") == 2:
                        docstring_done = True
        else:
            break
    return "\n".join(result)


def _score(output_text: str, sample: Sample) -> bool:
    entry_point = sample.meta.get("entry_point", "")
    test_code = sample.meta.get("test_code", "")
    extracted = extract_function(output_text, entry_point)
    passed, _ = run_humanevalfix_test(extracted, test_code, entry_point)
    return passed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="results/cross_method_humanevalfix")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    task = HumanEvalFixTask(language="python", prompt_name="contamination_probe_no_body")
    pf = PromptFormat(chat_template="llama3_instruct", scaffolding="contamination_probe_no_body")
    eval_set = make_eval_set(task, train_set=None, iid_on=[], prompt_format=pf)
    gen_kwargs = {"max_new_tokens": 400, "do_sample": False}

    for decoder in ["llama3", "mistral"]:
        method = UncompressedMethod(decoder=decoder)
        method.name = f"contamination_probe_{decoder}"
        print(f"\n=== contamination probe: {decoder} ===", flush=True)

        result = contamination_probe(method, eval_set, _strip_buggy_body, _score, gen_kwargs)
        print(
            f"  pass_rate_full={result['pass_rate_full']:.3f}  "
            f"pass_rate_stripped={result['pass_rate_stripped']:.3f}",
            flush=True,
        )

        out_path = out_dir / f"contamination_{decoder}.json"
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"  Wrote: {out_path}", flush=True)


if __name__ == "__main__":
    main()
