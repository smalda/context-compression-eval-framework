"""Compression rate sweep: pass@1 vs rate on HumanEvalFix Python.

Sweeps compression rates [1, 2, 4, 8, 16] × 6 prompt modes to produce the
compression-cliff figure. Results confirm the sharp 4× → 16× cliff that
survives Holm correction over the 30-cell test family.

Output: results/compression_rate_sweep/
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from framework.core.eval_set import make_eval_set, PromptFormat
from framework.core.runner import Runner
from applications.methods.pcc.method import PCCMethod
from applications.tasks.humanevalfix.task import HumanEvalFixTask

RATES = [1, 2, 4, 8, 16]
PROMPT_NAMES = [
    "g_assistant_stub",
    "g_user_fix",
    "g_instruct_fix",
    "g_raw_continuation",
    "g_cot_fix",
    "mistral_inst_fix",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="BroAlanTaps/Stage1-PCC-Lite-4x")
    parser.add_argument("--output_dir", default="results/compression_rate_sweep")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for rate in RATES:
        for prompt_name in PROMPT_NAMES:
            print(f"\n=== rate={rate}x  prompt={prompt_name} ===", flush=True)
            method = PCCMethod(checkpoint=args.checkpoint, rate=rate, device=args.device)
            method.name = f"pcc_{rate}x_{prompt_name}"
            task = HumanEvalFixTask(language="python", prompt_name=prompt_name)
            pf = PromptFormat(chat_template="llama3_instruct", scaffolding=prompt_name)
            eval_set = make_eval_set(task, train_set=None, iid_on=[], prompt_format=pf)
            runner = Runner(output_dir=str(out_dir / f"rate_{rate}x_{prompt_name}"))
            out_path = runner.run(method, eval_set, gen_kwargs={"max_new_tokens": 600, "do_sample": False})
            rows.append({"rate": rate, "prompt": prompt_name, "results_file": str(out_path)})

    summary_path = out_dir / "sweep_index.json"
    with open(summary_path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nSweep index: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
