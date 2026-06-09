# Tasks

Four task implementations, each subclassing `Task` from `framework/core/task.py`.

## HumanEvalFix (`humanevalfix/`)

Bug-fix evaluation on HumanEvalPack (`bigcode/humanevalpack`).

- **Loading:** `HumanEvalFixTask(language="python")` loads from HF Hub.
- **Context:** `prompt + buggy_solution` (the full buggy function with docstring).
- **Query:** loaded from `prompts/` (default: `g_assistant_stub.txt`).
- **Extraction:** `extraction.extract_function(raw, entry_point)` — AST-validated.
- **Test runner:** `test_runner.run_humanevalfix_test(code, test_code, entry_point)` — in-process `exec` with SIGALRM timeout.
- **Hierarchical axes:** `language` (use `iid_on=["language"]` for multilingual, `iid_on=[]` for single-language).
- **Prompts:** 9 canonical templates in `prompts/`.

## RunBugRun (`runbugrun/`)

In-distribution bug-fix evaluation on RunBugRun Python submissions.

- **Loading:** `RunBugRunTask.from_parquet(...)` or `.from_jsonl(...)`.
- **Context:** buggy solution source.
- **Hierarchical axes:** `problem_id` — **must** use `iid_on=["problem_id"]` for correct in-distribution evaluation. Row-shuffled splits inflate pass@1 by ~27 pp.
- **Test runner:** `test_runner.run_pass_at_1(code, tests)` — stdin/stdout comparison.
- **Data policy:** `data_policies.problem_id_disjoint_split` enforces disjoint splits.

## FineWeb Prose (`fineweb_prose/`)

Prose reconstruction probe: compress a passage, reproduce the first sentence.

- **Loading:** `FineWebProseTask("data/fineweb_prose/eval_subset.jsonl")`.
- **Hierarchical axes:** none (`iid_on=[]`).
- **Purpose:** detect prose-capability collapse after Stage-2 SFT.

## QA (`qa/`)

Open-domain QA reproduction on NQ, TriviaQA, HotpotQA, 2WikiMultihopQA.

- **Loading:** `QATask(dataset_name="nq_open", split="validation")`.
- **Hierarchical axes:** `dataset` (for multi-dataset strata).
- **Purpose:** reproduce the QA baselines from the original PCC paper.
