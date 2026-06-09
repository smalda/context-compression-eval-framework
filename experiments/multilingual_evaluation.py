"""Multilingual evaluation: HumanEvalFix pass@1 for Python, JS, Java, Go, C++.

Key finding: under Stage-2 SFT on Python RunBugRun, JavaScript pass@1
collapses from 43.9% to 1.2% — a dramatic cross-language generalisation failure
caused by the distribution-specific SFT.

Output: results/multilingual/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from framework.core.eval_set import make_eval_set, PromptFormat
from framework.core.runner import Runner
from applications.methods.pcc.method import PCCMethod
from applications.tasks.humanevalfix.task import HumanEvalFixTask

LANGUAGES = ["python", "javascript", "java", "go", "cpp"]
ZERO_SHOT_CKPT = "BroAlanTaps/Stage1-PCC-Lite-4x"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft_checkpoint", required=True)
    parser.add_argument("--output_dir", default="results/multilingual")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    runner = Runner(output_dir=args.output_dir)
    gen_kwargs = {"max_new_tokens": 600, "do_sample": False}

    conditions = [
        ("zero_shot", PCCMethod(checkpoint=ZERO_SHOT_CKPT, device=args.device)),
        ("sft", PCCMethod(checkpoint=args.sft_checkpoint, device=args.device)),
    ]

    results = {}
    for lang in LANGUAGES:
        results[lang] = {}
        for label, method in conditions:
            method.name = f"pcc_{label}_{lang}"
            task = HumanEvalFixTask(language=lang, prompt_name="g_assistant_multilang")
            pf = PromptFormat(chat_template="llama3_instruct", scaffolding=f"multilang_{lang}")
            eval_set = make_eval_set(task, train_set=None, iid_on=[], prompt_format=pf,
                                     architecture_strata=["language"])
            print(f"\n=== {lang} / {label} ({len(eval_set)} samples) ===", flush=True)
            out_path = runner.run(method, eval_set, gen_kwargs=gen_kwargs)
            results[lang][label] = str(out_path)
            print(f"  Wrote: {out_path}", flush=True)

    index_path = Path(args.output_dir) / "multilingual_index.json"
    with open(index_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nIndex: {index_path}", flush=True)


if __name__ == "__main__":
    main()
