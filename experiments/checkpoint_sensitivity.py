"""Checkpoint sensitivity: pass@1 vs training step for both SFT procedures.

Evaluates a sequence of training checkpoints on HumanEvalFix Python to
produce the learning-curve plots. Shows the original procedure peaking at
step 3100 (15.2%) and the clean-val procedure peaking at step 2900 (18.3%).

Output: results/checkpoint_sensitivity/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from framework.core.eval_set import make_eval_set, PromptFormat
from framework.core.runner import Runner
from applications.methods.pcc.method import PCCMethod
from applications.tasks.humanevalfix.task import HumanEvalFixTask


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint_dir",
        required=True,
        help="Root directory containing checkpoint-N subdirectories.",
    )
    parser.add_argument("--steps", nargs="+", type=int,
                        default=[500, 700, 1000, 1500, 2000, 2500, 2900, 3100, 3500])
    parser.add_argument("--output_dir", default="results/checkpoint_sensitivity")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    task = HumanEvalFixTask(language="python", prompt_name="g_assistant_stub")
    pf = PromptFormat(chat_template="llama3_instruct", scaffolding="g_assistant_stub")
    eval_set = make_eval_set(task, train_set=None, iid_on=[], prompt_format=pf)
    runner = Runner(output_dir=args.output_dir)
    gen_kwargs = {"max_new_tokens": 600, "do_sample": False}

    results = []
    for step in args.steps:
        ckpt = Path(args.checkpoint_dir) / f"checkpoint-{step}"
        if not ckpt.exists():
            print(f"  Skipping missing checkpoint: {ckpt}", flush=True)
            continue
        method = PCCMethod(checkpoint=str(ckpt), device=args.device)
        method.name = f"pcc_step{step}"
        print(f"\n=== step={step} ===", flush=True)
        out_path = runner.run(method, eval_set, gen_kwargs=gen_kwargs)
        results.append({"step": step, "results_file": str(out_path)})
        print(f"  Wrote: {out_path}", flush=True)

    index_path = Path(args.output_dir) / "checkpoint_index.json"
    with open(index_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nCheckpoint index: {index_path}", flush=True)


if __name__ == "__main__":
    main()
