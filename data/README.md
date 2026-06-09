# Data

Provenance and sha256 manifest for committed data files.

## Committed files

| File | Source | sha256 | Script to re-derive |
|---|---|---|---|
| `runbugrun_python/eval_set.json` | RunBugRun evaluation set (200 rows, problem-id-disjoint) | `c7aab6d7deb5002795ee3eae9de8af3e8142b993094afb29e9a28aa58044185e` | `applications/data_prep/prepare_runbugrun.py` |

## Derivable artifacts (not committed verbatim)

These are too large or license-encumbered for direct commit. Re-derive with:

```bash
python applications/data_prep/snapshot_humanevalfix.py
# → data/humanevalfix_python/problems.jsonl

python applications/data_prep/snapshot_multilingual.py
# → data/multilingual_humanevalfix/{python,js,java,go,cpp}/problems.jsonl

python applications/data_prep/snapshot_fineweb.py
# → data/fineweb_prose/eval_subset.jsonl

python applications/data_prep/prepare_runbugrun.py
# → data/runbugrun_python/train_50k.parquet
#   data/runbugrun_python/train_clean_val.parquet
#   data/runbugrun_python/eval_clean_200.jsonl
#   data/runbugrun_python/train_problem_ids.txt
```

All derivation scripts are deterministic (seed 42). They require HF Hub
network access and take under 10 minutes total on a CPU.

## Upstream sources

| Dataset | HF Hub name | License |
|---|---|---|
| HumanEvalFix Python | `bigcode/humanevalpack` | MIT |
| HumanEvalFix multilingual | `bigcode/humanevalpack` | MIT |
| RunBugRun | `alexandre-eymael/COFFEE` | Apache 2.0 |
| FineWeb | `HuggingFaceFW/fineweb` | ODC-BY |
