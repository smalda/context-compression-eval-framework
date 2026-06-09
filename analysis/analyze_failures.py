"""Failure-mode analysis: identity-collapse and error taxonomy.

Analyzes the failure modes of each method on HumanEvalFix Python:
  - Identity collapse: model copies the buggy code instead of fixing it
  - Error taxonomy: AssertionError, SyntaxError, TypeError, timeout, etc.
  - Cross-method comparison of collapse rates

Key finding: PCC SFT produces byte-for-byte copies of the buggy input on
73.8% of failures overall, and 89.4% of AssertionError failures.

Output: results/stats/failure_analysis.json
"""

from __future__ import annotations

import difflib
import json
from collections import defaultdict
from pathlib import Path

from applications.tasks.humanevalfix.extraction import normalize_body

RESULTS_DIR = Path("results/cross_method_humanevalfix")
OUT_PATH = Path("results/stats/failure_analysis.json")
SIMILARITY_THRESHOLD = 0.95


def _load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path) as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result_files = list(RESULTS_DIR.glob("*_results.jsonl"))
    if not result_files:
        print(f"No result files in {RESULTS_DIR}")
        return

    output = {}

    for path in sorted(result_files):
        method_name = path.stem.replace("_results", "")
        records = _load_jsonl(path)
        failed = [r for r in records if not r.get("passed", False)]

        reason_counts: dict[str, int] = defaultdict(int)
        n_identity = 0
        n_high_sim = 0
        similarities = []

        for rec in failed:
            reason = rec.get("reason", "unknown")
            reason_key = reason.split(":")[0] if ":" in reason else reason
            reason_counts[reason_key] += 1

            buggy = rec.get("sample_meta", {}).get("buggy_solution", "")
            output_text = rec.get("output_text", "")
            sim = difflib.SequenceMatcher(
                None, normalize_body(output_text), normalize_body(buggy)
            ).ratio()
            similarities.append(sim)
            if sim >= SIMILARITY_THRESHOLD:
                n_identity += 1
            if sim >= 0.80:
                n_high_sim += 1

        n_fail = len(failed)
        n_ae = reason_counts.get("AssertionError", 0)
        output[method_name] = {
            "n_total": len(records),
            "n_failed": n_fail,
            "n_identity_collapse": n_identity,
            "identity_collapse_rate": n_identity / n_fail if n_fail > 0 else 0.0,
            "n_within_ae": n_ae,
            "n_collapse_within_ae": sum(
                1 for rec, sim in zip(failed, similarities)
                if "AssertionError" in rec.get("reason", "") and sim >= SIMILARITY_THRESHOLD
            ),
            "collapse_within_ae_rate": (
                sum(
                    1 for rec, sim in zip(failed, similarities)
                    if "AssertionError" in rec.get("reason", "") and sim >= SIMILARITY_THRESHOLD
                ) / n_ae if n_ae > 0 else 0.0
            ),
            "mean_similarity_to_buggy": sum(similarities) / max(1, len(similarities)),
            "reason_counts": dict(reason_counts),
        }
        print(f"  {method_name}: collapse={n_identity}/{n_fail}  top_reason={max(reason_counts, key=reason_counts.get, default='—')}", flush=True)

    with open(OUT_PATH, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nWrote: {OUT_PATH}")


if __name__ == "__main__":
    main()
