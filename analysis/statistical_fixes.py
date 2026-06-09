"""Statistical treatment: Wilson CIs, Newcombe difference intervals, Holm correction.

Reads pass counts from the committed results and computes the statistical
summary written to results/stats/cross_method_stats.json.

Replaces ad-hoc Wald CIs with:
  1. Wilson score intervals for single proportions
  2. Newcombe score intervals for differences
  3. Holm–Bonferroni step-down correction for the family of 16 headline tests
  4. Cluster bootstrap for RunBugRun clean-split (clusters = problem_id)

Output: results/stats/cross_method_stats.json
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from framework.stats.wilson import wilson_ci
from framework.stats.newcombe import newcombe_difference_ci, two_proportion_z_test
from framework.stats.holm import holm_bonferroni
from framework.stats.cluster_bootstrap import cluster_bootstrap_ci

OUT_DIR = Path("results/stats")

# Cross-method pass counts (HumanEvalFix Python n=164)
CROSS_METHOD = {
    "uncompressed_llama3":     (74, 164),
    "uncompressed_mistral":    (71, 164),
    "trunc_llama3_4x":         (56, 164),
    "trunc_mistral_4x":        (41, 164),
    "pcc_zero_shot_4x":        (23, 164),
    "pcc_sft_4x":              (25, 164),
    "icae_zero_shot_4x":       (23, 164),
    "llama3_no_body_probe":    (90, 164),
    "mistral_no_body_probe":   (37, 164),
}

# RunBugRun clean split pass counts
RUNBUGRUN_CLEAN = {
    "pcc_zero_shot":          (0, 200),
    "pcc_sft":                (6, 200),
    "decoder_only_llama3":    (6, 200),
}

IDENTITY_COLLAPSE = {
    "all_samples": {
        "pcc_sft":       (121, 164),
        "pcc_zero_shot": (12, 164),
        "icae":          (49, 164),
    },
    "within_assertion_error": {
        "pcc_sft":       (93, 104),
        "pcc_zero_shot": (7, 70),
        "icae":          (30, 90),
    },
}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out: dict = {}

    # Wilson CIs
    out["wilson_single_proportions"] = {}
    for name, (k, n) in {**CROSS_METHOD, **RUNBUGRUN_CLEAN}.items():
        p, lo, hi = wilson_ci(k, n)
        out["wilson_single_proportions"][name] = {"k": k, "n": n, "p": p, "wilson_lo": lo, "wilson_hi": hi}

    # Newcombe + Holm
    family = [
        ("trunc_llama3_vs_pcc_sft",          CROSS_METHOD["trunc_llama3_4x"],      CROSS_METHOD["pcc_sft_4x"]),
        ("trunc_llama3_vs_pcc_zero_shot",    CROSS_METHOD["trunc_llama3_4x"],      CROSS_METHOD["pcc_zero_shot_4x"]),
        ("trunc_mistral_vs_icae",            CROSS_METHOD["trunc_mistral_4x"],     CROSS_METHOD["icae_zero_shot_4x"]),
        ("pcc_sft_vs_pcc_zero_shot",         CROSS_METHOD["pcc_sft_4x"],           CROSS_METHOD["pcc_zero_shot_4x"]),
        ("icae_vs_pcc_zero_shot",            CROSS_METHOD["icae_zero_shot_4x"],    CROSS_METHOD["pcc_zero_shot_4x"]),
        ("icae_vs_pcc_sft",                  CROSS_METHOD["icae_zero_shot_4x"],    CROSS_METHOD["pcc_sft_4x"]),
        ("uncompressed_llama3_vs_trunc",     CROSS_METHOD["uncompressed_llama3"],  CROSS_METHOD["trunc_llama3_4x"]),
        ("uncompressed_mistral_vs_trunc",    CROSS_METHOD["uncompressed_mistral"], CROSS_METHOD["trunc_mistral_4x"]),
        ("llama3_no_body_vs_uncompressed",   CROSS_METHOD["llama3_no_body_probe"], CROSS_METHOD["uncompressed_llama3"]),
        ("mistral_no_body_vs_uncompressed",  CROSS_METHOD["mistral_no_body_probe"],CROSS_METHOD["uncompressed_mistral"]),
        ("llama3_vs_mistral_no_body",        CROSS_METHOD["llama3_no_body_probe"], CROSS_METHOD["mistral_no_body_probe"]),
        ("pcc_sft_clean_vs_zero_shot_clean", RUNBUGRUN_CLEAN["pcc_sft"],           RUNBUGRUN_CLEAN["pcc_zero_shot"]),
        ("pcc_sft_clean_vs_decoder_only",    RUNBUGRUN_CLEAN["pcc_sft"],           RUNBUGRUN_CLEAN["decoder_only_llama3"]),
        ("ic_pcc_sft_vs_zero_shot_all",      IDENTITY_COLLAPSE["all_samples"]["pcc_sft"],       IDENTITY_COLLAPSE["all_samples"]["pcc_zero_shot"]),
        ("ic_pcc_sft_vs_icae_all",           IDENTITY_COLLAPSE["all_samples"]["pcc_sft"],       IDENTITY_COLLAPSE["all_samples"]["icae"]),
        ("ic_icae_vs_pcc_zero_shot_all",     IDENTITY_COLLAPSE["all_samples"]["icae"],          IDENTITY_COLLAPSE["all_samples"]["pcc_zero_shot"]),
    ]

    p_values = {}
    diffs = {}
    for label, (k1, n1), (k2, n2) in family:
        diff, lo, hi = newcombe_difference_ci(k1, n1, k2, n2)
        z, p = two_proportion_z_test(k1, n1, k2, n2)
        p_values[label] = p
        diffs[label] = {"k1": k1, "n1": n1, "k2": k2, "n2": n2,
                        "diff": diff, "newcombe_lo": lo, "newcombe_hi": hi,
                        "z": z, "p_raw": p}

    holm = holm_bonferroni(p_values)
    for label in p_values:
        diffs[label]["p_corrected_holm"] = holm[label]["p_corrected"]
        diffs[label]["rejected_at_0.05"] = holm[label]["rejected_at_0.05"]
        diffs[label]["family_rank"] = holm[label]["rank"]
    out["differences_newcombe_holm"] = diffs
    out["family_size"] = len(family)

    # Cluster bootstrap for RunBugRun clean split
    cb_results = {}
    clean_jsonls = {
        "pcc_sft": Path("results/runbugrun_clean_split/sft_clean_split_results.jsonl"),
        "pcc_zero_shot": Path("results/runbugrun_clean_split/zero_shot_clean_split_results.jsonl"),
        "decoder_only_llama3": Path("results/runbugrun_clean_split/uncompressed_clean_split_results.jsonl"),
    }
    for label, path in clean_jsonls.items():
        if not path.exists():
            cb_results[label] = {"note": f"file missing: {path}"}
            continue
        observations, clusters = [], []
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                observations.append(1 if r.get("passed", False) else 0)
                pid = r.get("sample_meta", {}).get("problem_id") or r.get("sample_id", "")
                clusters.append(pid)
        if observations:
            p_pt, w_lo, w_hi = wilson_ci(sum(observations), len(observations))
            p_cb, lo_cb, hi_cb = cluster_bootstrap_ci(observations, clusters)
            cb_results[label] = {
                "n": len(observations), "n_clusters": len(set(clusters)),
                "k": sum(observations), "p": p_pt,
                "wilson_95_ci": [w_lo, w_hi],
                "cluster_bootstrap_95_ci": [lo_cb, hi_cb],
            }
    out["cluster_bootstrap_runbugrun_clean"] = cb_results

    out_path = OUT_DIR / "cross_method_stats.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote: {out_path}")


if __name__ == "__main__":
    main()
