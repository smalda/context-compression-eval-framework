# Results

Cross-index: each headline number or figure from the thesis to the result file
and key that contains it.

## How to verify a number

```bash
# Example: verify PCC zero-shot pass@1 = 14.0%
jq '.wilson_single_proportions.pcc_zero_shot_4x' results/stats/cross_method_stats.json
# → {"k": 23, "n": 164, "p": 0.14024..., "wilson_lo": ..., "wilson_hi": ...}
```

## Key result files

| Content topic | File | Key |
|---|---|---|
| Cross-method pass@1 (Wilson CIs) | `stats/cross_method_stats.json` | `.wilson_single_proportions` |
| Newcombe difference CIs + Holm | `stats/cross_method_stats.json` | `.differences_newcombe_holm` |
| Cluster bootstrap (RunBugRun clean) | `stats/cross_method_stats.json` | `.cluster_bootstrap_runbugrun_clean` |
| Identity-collapse rates | `stats/cross_method_analysis.json` | `.<method>.identity_collapse_rate` |
| Per-task pass matrix (CSV) | `stats/per_task_matrix.csv` | columns = methods |
| Compute efficiency (latency, VRAM) | `compute_efficiency/compute_efficiency.json` | `.results[].latency_s` |
| Truncation-status stratification | `cross_method_humanevalfix/humanevalfix_stratified.json` | `.<method>.by_truncation_status` |
| RunBugRun clean split outputs | `runbugrun_clean_split/*.jsonl` | `passed`, `problem_id` per line |
| Training trajectory (clean-val) | `training_trajectory/cleanval_pass_at_one_log.jsonl` | `step`, `python_pass_1` |
| Training trajectory (trainer state) | `training_trajectory/cleanval_trainer_state.json` | — |

## Headline numbers (thesis §3)

| Claim | Value | Source |
|---|---|---|
| PCC zero-shot pass@1 at 4× | 14.0% | `stats/cross_method_stats.json` → `pcc_zero_shot_4x.p` |
| ICAE zero-shot pass@1 at 4× | 14.0% | `stats/cross_method_stats.json` → `icae_zero_shot_4x.p` |
| Truncation Llama-3 4× | 34.1% | `stats/cross_method_stats.json` → `trunc_llama3_4x.p` |
| Truncation Mistral 4× | 25.0% | `stats/cross_method_stats.json` → `trunc_mistral_4x.p` |
| Uncompressed Llama-3 | 45.1% | `stats/cross_method_stats.json` → `uncompressed_llama3.p` |
| Uncompressed Mistral | 43.3% | `stats/cross_method_stats.json` → `uncompressed_mistral.p` |
| Contamination probe Llama-3 | 54.9% | `stats/cross_method_stats.json` → `llama3_no_body_probe.p` |
| Contamination probe Mistral | 22.6% | `stats/cross_method_stats.json` → `mistral_no_body_probe.p` |
| PCC SFT clean-split pass@1 | 3.0% | `stats/cross_method_stats.json` → `pcc_sft.p` |
| PCC SFT identity-collapse | 73.8% | `stats/cross_method_analysis.json` → `pcc_sft_4x.identity_collapse_rate` |
| PCC SFT identity-collapse within AssertionError | 89.4% | `stats/cross_method_analysis.json` → `pcc_sft_4x.collapse_within_ae_rate` |
| JS pass@1 collapse (SFT) | 43.9% → 1.2% | `multilingual/multilingual_index.json` |
