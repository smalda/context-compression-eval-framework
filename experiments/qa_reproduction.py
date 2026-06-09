"""QA reproduction: verify PCC zero-shot F1/EM on NQ, TriviaQA, HotpotQA, 2WikiMultihopQA.

Reproduces the QA baselines from the original PCC paper under the unified
framework runner, using the same generation settings.

Output: results/qa_reproduction/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from framework.core.eval_set import make_eval_set, PromptFormat
from framework.core.runner import Runner
from applications.methods.pcc.method import PCCMethod
from applications.tasks.qa.task import QATask

QA_DATASETS = ["nq_open", "trivia_qa", "hotpot_qa", "2wikimultihop_qa"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="BroAlanTaps/Stage1-PCC-Lite-4x")
    parser.add_argument("--output_dir", default="results/qa_reproduction")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    method = PCCMethod(checkpoint=args.checkpoint, device=args.device)
    pf = PromptFormat(
        chat_template="pcc_qa",
        system_prompt="",
        scaffolding="Answer the question based on the context above.",
    )

    runner = Runner(output_dir=args.output_dir)
    results = {}

    for dataset_name in QA_DATASETS:
        print(f"\n=== {dataset_name} ===", flush=True)
        task = QATask(dataset_name=dataset_name, split="validation", max_samples=args.max_samples)
        eval_set = make_eval_set(task, train_set=None, iid_on=[], prompt_format=pf)
        out_path = runner.run(method, eval_set, gen_kwargs={"max_new_tokens": 64, "do_sample": False})
        results[dataset_name] = str(out_path)
        print(f"  Wrote: {out_path}", flush=True)

    summary_path = Path(args.output_dir) / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSummary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
