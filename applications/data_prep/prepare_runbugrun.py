"""Prepare the RunBugRun Python training and evaluation sets.

Downloads the full RunBugRun dataset from Hugging Face Hub, filters to Python
submissions with at least one test case, stratified-samples 50K rows, and
carves a problem-id-disjoint clean-val split.

Outputs (all written to ``data/runbugrun_python/``):
  - ``train_50k.parquet``          — 50K training rows (seed 42)
  - ``train_clean_val.parquet``    — ~1,945-row problem-id-disjoint val subset
  - ``eval_clean_200.jsonl``       — 200-row clean evaluation set
  - ``train_problem_ids.txt``      — one training problem_id per line

Usage
-----
::

    python applications/data_prep/prepare_runbugrun.py --output_dir data/runbugrun_python
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare RunBugRun Python data.")
    parser.add_argument("--output_dir", default="data/runbugrun_python")
    parser.add_argument("--n_train", type=int, default=50_000)
    parser.add_argument("--n_eval", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from datasets import load_dataset
    import pandas as pd
    from applications.tasks.runbugrun.data_policies import (
        problem_id_disjoint_split,
        subsample_balanced,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading RunBugRun from HF Hub...", flush=True)
    ds = load_dataset("alexandre-eymael/COFFEE", "train")  # RunBugRun Python
    all_rows = [r for r in ds["train"] if r.get("language") == "python"]
    print(f"  {len(all_rows):,} Python rows total", flush=True)

    # Filter: at least one test, non-empty buggy solution
    rows = [r for r in all_rows if r.get("tests") and r.get("buggy_solution", "").strip()]
    print(f"  {len(rows):,} rows after filtering", flush=True)

    # Subsample to 50K
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    train_rows = rows[: args.n_train]

    # Carve clean-val split (problem-id-disjoint)
    train_main, val_rows = problem_id_disjoint_split(train_rows, val_fraction=0.05, seed=args.seed)

    # Eval clean set: sample from rows NOT in train problem_ids
    train_pids = {r["problem_id"] for r in train_rows}
    held_out = [r for r in rows[args.n_train:] if r["problem_id"] not in train_pids]
    eval_rows = subsample_balanced(held_out, n=args.n_eval, seed=args.seed)

    # Save
    df_train = pd.DataFrame(train_main)
    df_train.to_parquet(out_dir / "train_50k.parquet", index=False, compression="snappy")
    print(f"  Wrote train_50k.parquet ({len(df_train):,} rows)", flush=True)

    df_val = pd.DataFrame(val_rows)
    df_val.to_parquet(out_dir / "train_clean_val.parquet", index=False, compression="snappy")
    print(f"  Wrote train_clean_val.parquet ({len(df_val):,} rows)", flush=True)

    with open(out_dir / "eval_clean_200.jsonl", "w") as f:
        for row in eval_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"  Wrote eval_clean_200.jsonl ({len(eval_rows)} rows)", flush=True)

    pids = sorted(train_pids)
    (out_dir / "train_problem_ids.txt").write_text("\n".join(pids) + "\n")
    print(f"  Wrote train_problem_ids.txt ({len(pids):,} unique problem_ids)", flush=True)


if __name__ == "__main__":
    main()
