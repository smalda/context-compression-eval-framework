"""Cross-method comparison on HumanEvalFix Python (n=164).

Evaluates all six conditions under identical prompt and decoding settings:
  - PCC zero-shot 4×          → 14.0% pass@1
  - PCC Stage-2 SFT 4×        → 15.2% pass@1
  - ICAE zero-shot 4×         → 14.0% pass@1
  - Truncation Llama-3 4×     → 34.1% pass@1
  - Truncation Mistral 4×     → 25.0% pass@1
  - Uncompressed Llama-3      → 45.1% pass@1
  - Uncompressed Mistral      → 43.3% pass@1

Output: results/cross_method_humanevalfix/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from framework.core.eval_set import make_eval_set, PromptFormat
from framework.core.runner import Runner
from applications.methods.pcc.method import PCCMethod
from applications.methods.icae.method import ICAEMethod
from applications.methods.truncation.method import TruncationMethod
from applications.methods.uncompressed.method import UncompressedMethod
from applications.tasks.humanevalfix.task import HumanEvalFixTask

ZERO_SHOT_CKPT = "BroAlanTaps/Stage1-PCC-Lite-4x"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft_checkpoint", required=True)
    parser.add_argument("--output_dir", default="results/cross_method_humanevalfix")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    task = HumanEvalFixTask(language="python", prompt_name="g_assistant_stub")
    pf = PromptFormat(chat_template="llama3_instruct", scaffolding="g_assistant_stub")
    eval_set = make_eval_set(task, train_set=None, iid_on=[], prompt_format=pf)
    runner = Runner(output_dir=args.output_dir)
    gen_kwargs = {"max_new_tokens": 600, "do_sample": False}

    conditions = [
        PCCMethod(checkpoint=ZERO_SHOT_CKPT, device=args.device),
        PCCMethod(checkpoint=args.sft_checkpoint, device=args.device),
        ICAEMethod(device=args.device),
        TruncationMethod(decoder="llama3", rate=4, device=args.device),
        TruncationMethod(decoder="mistral", rate=4, device=args.device),
        UncompressedMethod(decoder="llama3", device=args.device),
        UncompressedMethod(decoder="mistral", device=args.device),
    ]
    conditions[0].name = "pcc_zero_shot_4x"
    conditions[1].name = "pcc_sft_4x"

    for method in conditions:
        print(f"\n=== {method.name} ===", flush=True)
        out_path = runner.run(method, eval_set, gen_kwargs=gen_kwargs)
        print(f"  Wrote: {out_path}", flush=True)

    print(f"\nAll results in: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
