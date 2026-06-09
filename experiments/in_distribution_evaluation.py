"""In-distribution evaluation: three conditions on the clean RunBugRun split.

Evaluates on a problem-id-disjoint subset of RunBugRun Python (200 rows,
134 unique problem_ids) to provide a contamination-free in-distribution
pass@1 estimate. Results demonstrate the problem-id-leak artefact:
clean-split pass@1 is ~3.0% vs ~30.0% on the leaked split.

Conditions:
  1. PCC zero-shot 4×
  2. PCC Stage-2 SFT 4× (checkpoint-3100, original procedure)
  3. Uncompressed Llama-3 (decoder-only baseline)

Output: results/runbugrun_clean_split/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from framework.core.eval_set import make_eval_set, PromptFormat
from framework.core.runner import Runner
from applications.methods.pcc.method import PCCMethod
from applications.methods.uncompressed.method import UncompressedMethod
from applications.tasks.runbugrun.task import RunBugRunTask

ZERO_SHOT_CKPT = "BroAlanTaps/Stage1-PCC-Lite-4x"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft_checkpoint", required=True, help="Path to Stage-2 SFT checkpoint directory.")
    parser.add_argument("--eval_jsonl", default="data/runbugrun_python/eval_clean_200.jsonl")
    parser.add_argument("--train_parquet", default="data/runbugrun_python/train_50k.parquet")
    parser.add_argument("--output_dir", default="results/runbugrun_clean_split")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    pf = PromptFormat(chat_template="llama3_instruct", scaffolding="assistant_stub")

    eval_task = RunBugRunTask.from_jsonl(args.eval_jsonl)
    train_task = RunBugRunTask.from_parquet(args.train_parquet)

    # Enforce problem-id-disjoint split
    eval_set = make_eval_set(
        eval_task,
        train_set=train_task,
        iid_on=["problem_id"],
        prompt_format=pf,
    )
    print(f"Eval set: {len(eval_set)} samples (after disjoint filter)", flush=True)

    runner = Runner(output_dir=args.output_dir)
    gen_kwargs = {"max_new_tokens": 300, "do_sample": False}

    conditions = [
        ("zero_shot", PCCMethod(checkpoint=ZERO_SHOT_CKPT, device=args.device)),
        ("sft", PCCMethod(checkpoint=args.sft_checkpoint, device=args.device)),
        ("uncompressed", UncompressedMethod(decoder="llama3", device=args.device)),
    ]

    for label, method in conditions:
        method.name = f"{label}_clean_split"
        print(f"\n=== {label} ===", flush=True)
        out_path = runner.run(method, eval_set, gen_kwargs=gen_kwargs)
        print(f"  Wrote: {out_path}", flush=True)

    print(f"\nResults in: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
