# RunBugRun Python — data provenance

- **Source:** `alexandre-eymael/COFFEE` (RunBugRun Python submissions)
- **License:** Apache 2.0
- **Script to re-derive:** `applications/data_prep/prepare_runbugrun.py`
- **Committed files:**
  - `eval_set.json` — 200-row evaluation set (problem-id-disjoint from training 50K)
  - `eval_clean_200.jsonl` — same set in JSONL format
  - `train_problem_ids.txt` — unique problem_ids in the 50K training slice
- **Notes:** The 50K training parquet (`train_50k.parquet`) is not committed (>100MB). The clean-val parquet (`train_clean_val.parquet`) is not committed. Both are re-derivable deterministically with seed 42 using the script above.
