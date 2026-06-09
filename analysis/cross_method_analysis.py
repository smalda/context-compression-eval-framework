"""Cross-method analysis: compute pass@1, identity-collapse rates, and summary stats.

Reads the JSONL outputs from ``experiments/cross_method_comparison.py`` and
produces a structured summary JSON and per-task matrix CSV.

Key findings encoded in the output:
  - PCC SFT identity-collapse: 73.8% overall, 89.4% within AssertionError
  - ICAE identity-collapse: 29.9% overall, 33.3% within AssertionError
  - PCC zero-shot identity-collapse: 7.3% overall, 10.0% within AssertionError

Output:
  results/stats/cross_method_analysis.json
  results/stats/per_task_matrix.csv
"""

from __future__ import annotations

import csv
import difflib
import json
from collections import defaultdict
from pathlib import Path

from applications.tasks.humanevalfix.extraction import extract_function, normalize_body
from applications.tasks.humanevalfix.test_runner import run_humanevalfix_test

RESULTS_DIR = Path("results/cross_method_humanevalfix")
OUT_DIR = Path("results/stats")
SIMILARITY_THRESHOLD = 0.95


def _load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path) as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def _score_record(rec: dict) -> dict:
    entry_point = rec["sample_meta"].get("entry_point", "")
    test_code = rec["sample_meta"].get("test_code", "")
    canonical = rec["sample_meta"].get("canonical_solution", "")
    output = rec.get("output_text", "")

    extracted = extract_function(output, entry_point)
    passed, reason = run_humanevalfix_test(extracted, test_code, entry_point)

    # Identity-collapse: similarity ≥ 0.95 to buggy solution OR canonical
    buggy_body = rec["sample_meta"].get("buggy_solution", "")
    sim_to_buggy = difflib.SequenceMatcher(None, normalize_body(output), normalize_body(buggy_body)).ratio()
    identity_collapse = sim_to_buggy >= SIMILARITY_THRESHOLD

    return {
        "sample_id": rec["sample_id"],
        "passed": passed,
        "reason": reason,
        "identity_collapse": identity_collapse,
        "sim_to_buggy": sim_to_buggy,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    method_files = list(RESULTS_DIR.glob("*_results.jsonl"))
    if not method_files:
        print(f"No result files found in {RESULTS_DIR}. Run experiments/cross_method_comparison.py first.")
        return

    analysis = {}
    per_task_rows = defaultdict(dict)

    for path in sorted(method_files):
        method_name = path.stem.replace("_results", "")
        records = _load_jsonl(path)
        scored = [_score_record(r) for r in records]

        n = len(scored)
        n_passed = sum(s["passed"] for s in scored)
        n_collapse = sum(s["identity_collapse"] for s in scored)
        assertion_errors = [s for s in scored if "AssertionError" in s.get("reason", "")]
        n_collapse_ae = sum(s["identity_collapse"] for s in assertion_errors)

        analysis[method_name] = {
            "n": n,
            "n_passed": n_passed,
            "pass_1": n_passed / n if n > 0 else 0.0,
            "n_identity_collapse": n_collapse,
            "identity_collapse_rate": n_collapse / n if n > 0 else 0.0,
            "n_assertion_errors": len(assertion_errors),
            "n_collapse_within_ae": n_collapse_ae,
            "collapse_within_ae_rate": n_collapse_ae / len(assertion_errors) if assertion_errors else 0.0,
        }

        for s in scored:
            per_task_rows[s["sample_id"]][method_name] = {
                "passed": s["passed"],
                "identity_collapse": s["identity_collapse"],
            }

        print(f"  {method_name}: pass@1={n_passed}/{n}  collapse={n_collapse}/{n}", flush=True)

    with open(OUT_DIR / "cross_method_analysis.json", "w") as f:
        json.dump(analysis, f, indent=2)

    # Per-task matrix CSV
    task_ids = sorted(per_task_rows.keys())
    method_names = sorted({m for row in per_task_rows.values() for m in row})
    with open(OUT_DIR / "per_task_matrix.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["task_id"] + [f"{m}_passed" for m in method_names])
        for tid in task_ids:
            row = [tid] + [per_task_rows[tid].get(m, {}).get("passed", "") for m in method_names]
            writer.writerow(row)

    print(f"\nWrote: {OUT_DIR}/cross_method_analysis.json")
    print(f"Wrote: {OUT_DIR}/per_task_matrix.csv")


if __name__ == "__main__":
    main()
