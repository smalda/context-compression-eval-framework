#!/usr/bin/env bash
# reproduce_quick.sh — Eval-only reproduction against the released checkpoints.
#
# Downloads the released checkpoints from HF Hub and re-runs the key
# evaluation conditions (no training). Total wall-clock: ~6 hours.
#
# Requires: Python 3.11, one A100 40GB, ~30GB disk, HF Hub network access,
#           huggingface-cli login.
#
# Usage:
#   bash experiments/reproduce_quick.sh
set -euo pipefail

echo "=== Step 1: Download released checkpoints (~10 min) ==="
python applications/data_prep/download_checkpoint.py --procedure original
python applications/data_prep/download_checkpoint.py --procedure cleanval

SFT_CKPT="checkpoints/original"
CLEANVAL_CKPT="checkpoints/cleanval"

echo "=== Step 2: Snapshot evaluation datasets (~5 min) ==="
python applications/data_prep/snapshot_humanevalfix.py
python applications/data_prep/prepare_runbugrun.py --n_train 0  # eval only

echo "=== Step 3: Cross-method comparison on HumanEvalFix Python (~2 h) ==="
python experiments/cross_method_comparison.py --sft_checkpoint "${SFT_CKPT}"

echo "=== Step 4: In-distribution clean-split evaluation (~1 h) ==="
python experiments/in_distribution_evaluation.py \
    --sft_checkpoint "${SFT_CKPT}" \
    --eval_jsonl data/runbugrun_python/eval_clean_200.jsonl \
    --train_parquet data/runbugrun_python/train_50k.parquet

echo "=== Step 5: Contamination probe (~2 h) ==="
python experiments/contamination_probe.py

echo "=== Step 6: Statistical analysis ==="
python analysis/statistical_fixes.py

echo ""
echo "=== Quick reproduction complete ==="
echo "Key numbers are in: results/cross_method_humanevalfix/ and results/runbugrun_clean_split/"
echo "To verify pass@1 numbers, compare against results/stats/cross_method_stats.json"
