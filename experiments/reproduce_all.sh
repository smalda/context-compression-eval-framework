#!/usr/bin/env bash
# reproduce_all.sh — End-to-end reproduction from scratch.
#
# Requires: Python 3.11, one A100 40GB, ~60GB disk, HF Hub network access.
# Total wall-clock: ~30 hours.
#
# Usage:
#   export SFT_CKPT=checkpoints/original/checkpoint-3100
#   export CLEANVAL_CKPT=checkpoints/cleanval/checkpoint-2900
#   bash experiments/reproduce_all.sh
set -euo pipefail

SFT_CKPT="${SFT_CKPT:-checkpoints/original/checkpoint-3100}"
CLEANVAL_CKPT="${CLEANVAL_CKPT:-checkpoints/cleanval/checkpoint-2900}"

echo "=== Step 1: Snapshot datasets (~10 min) ==="
python applications/data_prep/snapshot_humanevalfix.py
python applications/data_prep/snapshot_multilingual.py
python applications/data_prep/snapshot_fineweb.py
python applications/data_prep/prepare_runbugrun.py

echo "=== Step 2: QA reproduction (~1 h) ==="
python experiments/qa_reproduction.py --checkpoint BroAlanTaps/Stage1-PCC-Lite-4x

echo "=== Step 3: Compression rate sweep (~4 h) ==="
python experiments/compression_rate_sweep.py --checkpoint BroAlanTaps/Stage1-PCC-Lite-4x

echo "=== Step 4: Stage-2 SFT training — original procedure (~6.5 h) ==="
python applications/methods/pcc/train.py --config original --data_dir data/runbugrun_python \
    --output_dir checkpoints/original

echo "=== Step 5: Stage-2 SFT training — clean-val procedure (~6.5 h) ==="
python applications/methods/pcc/train.py --config cleanval --data_dir data/runbugrun_python \
    --output_dir checkpoints/cleanval

echo "=== Step 6: Cross-method comparison (~2 h) ==="
python experiments/cross_method_comparison.py --sft_checkpoint "${SFT_CKPT}"

echo "=== Step 7: In-distribution evaluation (clean split) (~1 h) ==="
python experiments/in_distribution_evaluation.py \
    --sft_checkpoint "${SFT_CKPT}" \
    --eval_jsonl data/runbugrun_python/eval_clean_200.jsonl \
    --train_parquet data/runbugrun_python/train_50k.parquet

echo "=== Step 8: Checkpoint sensitivity (~2 h) ==="
python experiments/checkpoint_sensitivity.py --checkpoint_dir checkpoints/original
python experiments/checkpoint_sensitivity.py --checkpoint_dir checkpoints/cleanval \
    --output_dir results/checkpoint_sensitivity_cleanval

echo "=== Step 9: Compute efficiency (~1 h) ==="
python experiments/compute_efficiency.py --sft_checkpoint "${SFT_CKPT}"

echo "=== Step 10: Multilingual evaluation (~2 h) ==="
python experiments/multilingual_evaluation.py --sft_checkpoint "${SFT_CKPT}"

echo "=== Step 11: Prose capability probe (~30 min) ==="
python experiments/prose_capability_probe.py --sft_checkpoint "${SFT_CKPT}" \
    --eval_jsonl data/fineweb_prose/eval_subset.jsonl

echo "=== Step 12: Contamination probe (~2 h) ==="
python experiments/contamination_probe.py

echo "=== Step 13: Truncation sanity controls (~1 h) ==="
python experiments/truncation_sanity_controls.py

echo "=== Step 14: Analysis ==="
python analysis/cross_method_analysis.py
python analysis/statistical_fixes.py
python analysis/stratify_humanevalfix.py
python analysis/analyze_failures.py
python analysis/generate_figures.py

echo ""
echo "=== Reproduction complete ==="
echo "Results in: results/"
echo "Figures in: thesis/figures/"
