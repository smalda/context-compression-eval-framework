# Data preparation

Scripts that derive or snapshot the datasets used in the experiments.

| Script | What it produces |
|---|---|
| `prepare_runbugrun.py` | `data/runbugrun_python/`: 50K train parquet, clean-val parquet, 200-row eval JSONL, problem-id list |
| `snapshot_humanevalfix.py` | `data/humanevalfix_python/problems.jsonl` — versioned snapshot of `bigcode/humanevalpack` Python |
| `snapshot_multilingual.py` | `data/multilingual_humanevalfix/{python,js,java,go,cpp}/problems.jsonl` |
| `snapshot_fineweb.py` | `data/fineweb_prose/eval_subset.jsonl` — 500-doc deterministic subset |
| `download_checkpoint.py` | Downloads a released PCC checkpoint from HF Hub |

All scripts are deterministic (seed 42) and re-runnable. They require HF Hub
network access and `huggingface-cli login` for gated datasets.

Run order for a full environment setup:

```bash
python applications/data_prep/snapshot_humanevalfix.py
python applications/data_prep/snapshot_multilingual.py
python applications/data_prep/snapshot_fineweb.py
python applications/data_prep/prepare_runbugrun.py
python applications/data_prep/download_checkpoint.py --procedure cleanval
```
