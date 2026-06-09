"""PCC Stage-2 SFT training launcher.

Trains a PCC model from a Stage-1 checkpoint on RunBugRun 50K using the
HuggingFace ``Trainer``. Two training procedures are supported, differing only
in how the validation split is constructed (controlled by ``--config``):

- ``original``  : validation split is row-shuffled (``iid_on=[]``).
  Produces the checkpoint-3100 result (15.2% on HumanEvalFix Python).
- ``cleanval``  : validation split is problem-id-disjoint (``iid_on=["problem_id"]``).
  Produces the checkpoint-2900 result (18.3% on HumanEvalFix Python).

Usage
-----
::

    python applications/methods/pcc/train.py --config original --data_dir data/runbugrun_python
    python applications/methods/pcc/train.py --config cleanval  --data_dir data/runbugrun_python

Checkpoints are written to ``output_dir`` (default ``checkpoints/<config>``).
The pass@1 callback writes to ``<output_dir>/pass_at_one_log.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _load_config(config_name: str) -> dict:
    config_path = Path(__file__).parent / "configs" / f"{config_name}.json"
    with config_path.open() as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="PCC Stage-2 SFT training")
    parser.add_argument(
        "--config",
        choices=["original", "cleanval"],
        required=True,
        help="Training configuration: 'original' (row-shuffled val) or 'cleanval' (problem-id-disjoint val).",
    )
    parser.add_argument(
        "--data_dir",
        default="data/runbugrun_python",
        help="Directory containing train_50k.parquet and (for cleanval) train_clean_val.parquet.",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Checkpoint output directory. Defaults to checkpoints/<config>.",
    )
    parser.add_argument(
        "--pcc_repo",
        default=None,
        help="Path to the vendored PCC repository (applications/methods/pcc/vendored_pcc).",
    )
    args = parser.parse_args()

    cfg = _load_config(args.config)
    output_dir = args.output_dir or f"checkpoints/{args.config}"
    pcc_repo = args.pcc_repo or str(Path(__file__).parent / "vendored_pcc")

    sys.path.insert(0, pcc_repo)
    os.chdir(pcc_repo)

    import torch
    import pandas as pd
    from datasets import Dataset
    from transformers import TrainingArguments, Trainer

    from applications.methods.pcc.pass_at_one_callback import PassAtOneCallback

    # Load and preprocess training data
    data_dir = Path(args.data_dir)
    train_df = pd.read_parquet(data_dir / "train_50k.parquet")

    if args.config == "cleanval":
        val_df = pd.read_parquet(data_dir / "train_clean_val.parquet")
        train_ids = set(train_df["problem_id"].unique())
        assert not (train_ids & set(val_df["problem_id"].unique())), (
            "Validation set contains problem_ids present in training set. "
            "Run applications/data_prep/prepare_runbugrun.py to re-derive the clean split."
        )
    else:
        # Original: row-shuffled 5% validation split
        val_df = train_df.sample(frac=0.05, random_state=42)
        train_df = train_df.drop(val_df.index)

    train_dataset = Dataset.from_pandas(train_df.reset_index(drop=True))
    val_dataset = Dataset.from_pandas(val_df.reset_index(drop=True))

    # Preprocess (tokenize into compress_ids)
    from applications.methods.pcc.method import PCCMethod, SEGMENT_LENGTH
    method = PCCMethod(checkpoint=cfg["stage1_checkpoint"])
    method._load()

    def tokenize(batch):
        compress_ids_list = []
        for buggy in batch["buggy_solution"]:
            ids = method._tok(buggy, return_tensors=None)["input_ids"]
            compress_ids_list.append(ids)
        return {"compress_ids": compress_ids_list}

    train_dataset = train_dataset.map(tokenize, batched=True, batch_size=256)
    val_dataset = val_dataset.map(tokenize, batched=True, batch_size=256)

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=cfg["num_epochs"],
        per_device_train_batch_size=cfg["batch_size"],
        learning_rate=cfg["learning_rate"],
        warmup_steps=cfg["warmup_steps"],
        save_steps=cfg["save_steps"],
        save_total_limit=cfg["save_total_limit"],
        logging_steps=50,
        evaluation_strategy="steps",
        eval_steps=cfg["eval_steps"],
        fp16=False,
        bf16=True,
        dataloader_num_workers=4,
        report_to="none",
    )

    # Load tests for the pass@1 callback
    tests_file = data_dir / ".." / "runbugrun_db" / "tests_by_problem.json"
    callback = PassAtOneCallback(
        eval_dataset=val_dataset,
        every_n_steps=cfg["callback_eval_steps"],
        max_new_token=300,
    )

    trainer = Trainer(
        model=method._model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        callbacks=[callback],
    )
    trainer.train(resume_from_checkpoint=cfg.get("resume_from_checkpoint"))


if __name__ == "__main__":
    main()
