"""Stratified analysis: pass@1 by truncation status (truncated vs full context).

Splits HumanEvalFix results by whether the input context was truncated in
the PCC compression step and reports per-stratum pass@1.

Key finding: Stage-2 SFT hurts non-truncated samples (−4.2 pp) while
apparently helping truncated samples (+8.8 pp), due to identity-collapse
coincidentally passing tests.

Output: results/cross_method_humanevalfix/humanevalfix_stratified.json
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from framework.stats.wilson import wilson_ci

RESULTS_DIR = Path("results/cross_method_humanevalfix")
OUT_PATH = RESULTS_DIR / "humanevalfix_stratified.json"


def _load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path) as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def main() -> None:
    result_files = list(RESULTS_DIR.glob("*_results.jsonl"))
    if not result_files:
        print(f"No result files in {RESULTS_DIR}. Run experiments/cross_method_comparison.py first.")
        return

    output: dict = {}

    for path in sorted(result_files):
        method_name = path.stem.replace("_results", "")
        records = _load_jsonl(path)

        # Parse passed + truncation_status from records
        by_status: dict[str, list[bool]] = defaultdict(list)
        for rec in records:
            compress_meta = rec.get("compress_telemetry", {})
            status = compress_meta.get("truncation_status", "unknown")
            strata = rec.get("strata_values", {})
            status = strata.get("truncation_status", status)
            passed = rec.get("passed", False)
            by_status[status].append(passed)

        strata_stats = {}
        for status, passed_list in sorted(by_status.items()):
            n = len(passed_list)
            k = sum(passed_list)
            p, lo, hi = wilson_ci(k, n)
            strata_stats[status] = {"n": n, "k": k, "p": p, "wilson_lo": lo, "wilson_hi": hi}

        all_passed = [p for pl in by_status.values() for p in pl]
        n, k = len(all_passed), sum(all_passed)
        p_all, lo_all, hi_all = wilson_ci(k, n)
        output[method_name] = {
            "overall": {"n": n, "k": k, "p": p_all, "wilson_lo": lo_all, "wilson_hi": hi_all},
            "by_truncation_status": strata_stats,
        }
        print(f"  {method_name}: overall={k}/{n}={p_all*100:.1f}%  strata={list(by_status.keys())}", flush=True)

    with open(OUT_PATH, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nWrote: {OUT_PATH}")


if __name__ == "__main__":
    main()
