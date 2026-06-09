"""Prose capability probe: can the model still reconstruct prose after code SFT?

Compresses FineWeb prose passages and asks the model to reproduce the first
sentence. Measures whether Stage-2 SFT on RunBugRun degrades prose reconstruction
(a cross-task capability transfer test).

Output: results/prose_probe/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from framework.core.eval_set import make_eval_set, PromptFormat
from framework.core.runner import Runner
from applications.methods.pcc.method import PCCMethod
from applications.tasks.fineweb_prose.task import FineWebProseTask

ZERO_SHOT_CKPT = "BroAlanTaps/Stage1-PCC-Lite-4x"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft_checkpoint", required=True)
    parser.add_argument("--eval_jsonl", default="data/fineweb_prose/eval_subset.jsonl")
    parser.add_argument("--output_dir", default="results/prose_probe")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    task = FineWebProseTask(args.eval_jsonl)
    pf = PromptFormat(chat_template="llama3_instruct", scaffolding="reproduce_first_sentence")
    eval_set = make_eval_set(task, train_set=None, iid_on=[], prompt_format=pf)
    runner = Runner(output_dir=args.output_dir)
    gen_kwargs = {"max_new_tokens": 128, "do_sample": False}

    for label, ckpt in [("zero_shot", ZERO_SHOT_CKPT), ("sft", args.sft_checkpoint)]:
        method = PCCMethod(checkpoint=ckpt, device=args.device)
        method.name = f"pcc_{label}_prose"
        print(f"\n=== {label} ===", flush=True)
        out_path = runner.run(method, eval_set, gen_kwargs=gen_kwargs)
        print(f"  Wrote: {out_path}", flush=True)

    print(f"\nResults in: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
