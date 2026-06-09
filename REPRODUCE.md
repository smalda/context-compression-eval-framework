# Reproduction guide

## Requirements

- Python 3.11
- One A100 40GB (or equivalent 40GB+ GPU)
- ~60 GB free disk
- Hugging Face Hub network access
- `huggingface-cli login` (for gated model weights)

## Install

```bash
pip install -r requirements.txt
huggingface-cli login
```

## Eval-only (~6 hours, uses released checkpoints)

Downloads the two released SFT checkpoints and re-runs the key evaluation
conditions without training.

```bash
bash experiments/reproduce_quick.sh
```

Key results will be in `results/cross_method_humanevalfix/` and
`results/runbugrun_clean_split/`. Compare against
`results/stats/cross_method_stats.json` to verify headline numbers.

## End-to-end (~30 hours, includes training)

Re-derives everything from scratch including both Stage-2 SFT runs.

```bash
export SFT_CKPT=checkpoints/original/checkpoint-3100
export CLEANVAL_CKPT=checkpoints/cleanval/checkpoint-2900
bash experiments/reproduce_all.sh
```

### Step-by-step with wall-clock estimates

| Step | Script | Estimated time |
|---|---|---|
| 1. Snapshot datasets | `snapshot_*.py` + `prepare_runbugrun.py` | ~10 min |
| 2. QA reproduction | `qa_reproduction.py` | ~1 h |
| 3. Compression rate sweep | `compression_rate_sweep.py` | ~4 h |
| 4. Stage-2 SFT (original procedure) | `pcc/train.py --config original` | ~6.5 h |
| 5. Stage-2 SFT (clean-val procedure) | `pcc/train.py --config cleanval` | ~6.5 h |
| 6. Cross-method comparison | `cross_method_comparison.py` | ~2 h |
| 7. In-distribution eval (clean split) | `in_distribution_evaluation.py` | ~1 h |
| 8. Checkpoint sensitivity | `checkpoint_sensitivity.py` × 2 | ~2 h |
| 9. Compute efficiency | `compute_efficiency.py` | ~1 h |
| 10. Multilingual evaluation | `multilingual_evaluation.py` | ~2 h |
| 11. Prose capability probe | `prose_capability_probe.py` | ~30 min |
| 12. Contamination probe | `contamination_probe.py` | ~2 h |
| 13. Truncation sanity controls | `truncation_sanity_controls.py` | ~1 h |
| 14. Analysis + figures | `analysis/*.py` | ~5 min |

Total: ~30 h (dominated by the two training runs).

## Vendored PCC dependency

The PCC model code is not included in this repository. Before running any
PCC-based experiment, clone the upstream repository:

```bash
git clone https://github.com/Xnhyacinth/PCC applications/methods/pcc/vendored_pcc
cd applications/methods/pcc/vendored_pcc
git apply ../patches/train.py.patch
```

## Verification

After running the quick reproduction path, verify the key headline numbers:

```bash
python -c "
import json
stats = json.load(open('results/stats/cross_method_stats.json'))
w = stats['wilson_single_proportions']
print('PCC zero-shot pass@1:', round(w['pcc_zero_shot_4x']['p'] * 100, 1), '% (expected 14.0%)')
print('Truncation Llama-3 pass@1:', round(w['trunc_llama3_4x']['p'] * 100, 1), '% (expected 34.1%)')
print('Uncompressed Llama-3 pass@1:', round(w['uncompressed_llama3']['p'] * 100, 1), '% (expected 45.1%)')
"
```
