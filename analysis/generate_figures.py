"""Generate all thesis figures from the results directory.

Reads results from results/ and writes figures to thesis/figures/.
All figure files are named to match the thesis cross-references:
  fig_3_1_method_comparison.{png,pdf}
  fig_3_2_compression_cliff.{png,pdf}
  fig_3_3_training_metrics.png
  fig_3_4_stratified.{png,pdf}
  fig_3_5_identity_collapse.{png,pdf}
  fig_3_6_cross_llm_contamination.{png,pdf}
  fig_3_7_runbugrun_split.{png,pdf}
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

FIGURES_DIR = Path("thesis/figures")
STATS_DIR = Path("results/stats")
EFFICIENCY_DIR = Path("results/compute_efficiency")
TRAJECTORY_DIR = Path("results/training_trajectory")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def _load_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def fig_method_comparison() -> None:
    """Bar chart: pass@1 for all 7 methods on HumanEvalFix Python."""
    stats_path = STATS_DIR / "cross_method_stats.json"
    if not stats_path.exists():
        print(f"  Skipping fig_3_1 (missing {stats_path})", flush=True)
        return

    stats = _load_json(stats_path)
    wilson = stats.get("wilson_single_proportions", {})

    methods = ["uncompressed_llama3", "uncompressed_mistral", "trunc_llama3_4x",
               "trunc_mistral_4x", "pcc_zero_shot_4x", "pcc_sft_4x", "icae_zero_shot_4x"]
    labels = ["Uncompressed\nLlama-3", "Uncompressed\nMistral", "Trunc\nLlama-3 4×",
              "Trunc\nMistral 4×", "PCC\nzero-shot 4×", "PCC\nSFT 4×", "ICAE\nzero-shot 4×"]
    colors = ["#2196F3", "#03A9F4", "#FF9800", "#FFC107", "#F44336", "#E91E63", "#9C27B0"]

    ps = [wilson.get(m, {}).get("p", 0.0) * 100 for m in methods]
    los = [wilson.get(m, {}).get("wilson_lo", 0.0) * 100 for m in methods]
    his = [wilson.get(m, {}).get("wilson_hi", 0.0) * 100 for m in methods]
    errs = [[p - lo for p, lo in zip(ps, los)], [hi - p for p, hi in zip(ps, his)]]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = range(len(methods))
    bars = ax.bar(x, ps, color=colors, alpha=0.85, yerr=errs, capsize=4, error_kw={"lw": 1.5})
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("pass@1 (%)", fontsize=11)
    ax.set_title("Cross-method comparison — HumanEvalFix Python (n=164)", fontsize=12)
    ax.set_ylim(0, 65)
    ax.axhline(0, color="black", lw=0.5)
    for bar, p in zip(bars, ps):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{p:.1f}%", ha="center", va="bottom", fontsize=8)

    for ext in ("png", "pdf"):
        fig.savefig(FIGURES_DIR / f"fig_3_1_method_comparison.{ext}", bbox_inches="tight", dpi=150)
    plt.close(fig)
    print("  fig_3_1_method_comparison saved", flush=True)


def fig_compression_cliff() -> None:
    """Line plot: pass@1 vs compression rate for 6 prompt modes."""
    sweep_index = Path("results/compression_rate_sweep/sweep_index.json")
    if not sweep_index.exists():
        print(f"  Skipping fig_3_2 (missing sweep results)", flush=True)
        return

    index = _load_json(sweep_index)
    from collections import defaultdict
    by_prompt: dict[str, dict] = defaultdict(dict)
    for entry in index:
        by_prompt[entry["prompt"]][entry["rate"]] = entry.get("pass_1", 0.0)

    fig, ax = plt.subplots(figsize=(8, 5))
    rates = [1, 2, 4, 8, 16]
    for prompt, rate_map in by_prompt.items():
        ys = [rate_map.get(r, 0.0) * 100 for r in rates]
        ax.plot(rates, ys, marker="o", label=prompt)

    ax.set_xscale("log", base=2)
    ax.set_xticks(rates)
    ax.set_xticklabels([f"{r}×" for r in rates])
    ax.set_xlabel("Compression rate", fontsize=11)
    ax.set_ylabel("pass@1 (%)", fontsize=11)
    ax.set_title("Compression-rate sweep — HumanEvalFix Python", fontsize=12)
    ax.legend(fontsize=8, ncol=2)

    for ext in ("png", "pdf"):
        fig.savefig(FIGURES_DIR / f"fig_3_2_compression_cliff.{ext}", bbox_inches="tight", dpi=150)
    plt.close(fig)
    print("  fig_3_2_compression_cliff saved", flush=True)


def fig_training_metrics() -> None:
    """Line plot: pass@1 during training for both procedures."""
    cleanval_log = TRAJECTORY_DIR / "cleanval_pass_at_one_log.jsonl"
    original_log = TRAJECTORY_DIR / "original_pass_at_one_log.jsonl" if (
        TRAJECTORY_DIR / "original_pass_at_one_log.jsonl"
    ).exists() else None

    if not cleanval_log.exists():
        print(f"  Skipping fig_3_3 (missing training log)", flush=True)
        return

    def _load_log(path: Path) -> tuple[list, list]:
        steps, pass1s = [], []
        with open(path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    steps.append(r["step"])
                    pass1s.append(r["python_pass_1"] * 100)
        return steps, pass1s

    fig, ax = plt.subplots(figsize=(8, 4))
    steps_cv, p1_cv = _load_log(cleanval_log)
    ax.plot(steps_cv, p1_cv, label="clean-val procedure", color="#4CAF50", linewidth=2)
    if original_log and Path(original_log).exists():
        steps_or, p1_or = _load_log(Path(original_log))
        ax.plot(steps_or, p1_or, label="original procedure", color="#FF9800", linewidth=2, linestyle="--")

    ax.set_xlabel("Training step", fontsize=11)
    ax.set_ylabel("pass@1 (%)", fontsize=11)
    ax.set_title("Pass@1 during Stage-2 SFT training", fontsize=12)
    ax.legend(fontsize=9)

    fig.savefig(FIGURES_DIR / "fig_3_3_training_metrics.png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    print("  fig_3_3_training_metrics saved", flush=True)


def fig_stratified() -> None:
    """Grouped bar: pass@1 by truncation status."""
    strat_path = Path("results/cross_method_humanevalfix/humanevalfix_stratified.json")
    if not strat_path.exists():
        print(f"  Skipping fig_3_4 (missing {strat_path})", flush=True)
        return

    data = _load_json(strat_path)
    methods_of_interest = ["pcc_zero_shot_4x", "pcc_sft_4x", "trunc_llama3_4x"]
    statuses = ["full", "truncated"]

    fig, ax = plt.subplots(figsize=(7, 4))
    x = range(len(methods_of_interest))
    width = 0.3
    for i, status in enumerate(statuses):
        ps = [data.get(m, {}).get("by_truncation_status", {}).get(status, {}).get("p", 0.0) * 100
              for m in methods_of_interest]
        offset = (i - len(statuses) / 2 + 0.5) * width
        ax.bar([xi + offset for xi in x], ps, width=width, label=status, alpha=0.85)

    ax.set_xticks(list(x))
    ax.set_xticklabels(["PCC zero-shot", "PCC SFT", "Truncation"], fontsize=9)
    ax.set_ylabel("pass@1 (%)", fontsize=11)
    ax.set_title("Pass@1 by truncation status", fontsize=12)
    ax.legend(fontsize=9)

    for ext in ("png", "pdf"):
        fig.savefig(FIGURES_DIR / f"fig_3_4_stratified.{ext}", bbox_inches="tight", dpi=150)
    plt.close(fig)
    print("  fig_3_4_stratified saved", flush=True)


def fig_identity_collapse() -> None:
    """Bar chart: identity-collapse rate per method."""
    analysis_path = STATS_DIR / "cross_method_analysis.json"
    if not analysis_path.exists():
        print(f"  Skipping fig_3_5 (missing {analysis_path})", flush=True)
        return

    data = _load_json(analysis_path)
    methods = ["pcc_sft_4x", "icae_zero_shot_4x", "pcc_zero_shot_4x", "trunc_llama3_4x"]
    labels = ["PCC SFT 4×", "ICAE zero-shot", "PCC zero-shot", "Truncation Llama-3"]
    rates = [data.get(m, {}).get("identity_collapse_rate", 0.0) * 100 for m in methods]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(labels, rates, color=["#E91E63", "#9C27B0", "#F44336", "#FF9800"], alpha=0.85)
    ax.set_ylabel("Identity-collapse rate (%)", fontsize=11)
    ax.set_title("Identity collapse: model copies buggy input", fontsize=12)
    for bar, r in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{r:.1f}%", ha="center", va="bottom", fontsize=9)

    for ext in ("png", "pdf"):
        fig.savefig(FIGURES_DIR / f"fig_3_5_identity_collapse.{ext}", bbox_inches="tight", dpi=150)
    plt.close(fig)
    print("  fig_3_5_identity_collapse saved", flush=True)


def fig_contamination() -> None:
    """Bar chart: contamination probe results (Llama-3 vs Mistral)."""
    fig, ax = plt.subplots(figsize=(6, 4))
    models = ["Llama-3", "Mistral"]
    probe_rates = [54.9, 22.6]
    full_rates = [45.1, 43.3]

    x = range(len(models))
    width = 0.35
    ax.bar([xi - width / 2 for xi in x], probe_rates, width=width, label="Signature-only (probe)", color="#F44336", alpha=0.85)
    ax.bar([xi + width / 2 for xi in x], full_rates, width=width, label="Full context", color="#2196F3", alpha=0.85)
    ax.set_xticks(list(x))
    ax.set_xticklabels(models)
    ax.set_ylabel("pass@1 (%)", fontsize=11)
    ax.set_title("Contamination probe: signature-only vs full context", fontsize=12)
    ax.legend(fontsize=9)

    for ext in ("png", "pdf"):
        fig.savefig(FIGURES_DIR / f"fig_3_6_cross_llm_contamination.{ext}", bbox_inches="tight", dpi=150)
    plt.close(fig)
    print("  fig_3_6_cross_llm_contamination saved", flush=True)


def fig_runbugrun_split() -> None:
    """Bar chart: leaked vs clean split pass@1 for PCC SFT."""
    fig, ax = plt.subplots(figsize=(6, 4))
    conditions = ["PCC SFT\n(leaked split)", "PCC SFT\n(clean split)", "Uncompressed\nLlama-3 (clean)"]
    pass1s = [30.0, 3.0, 3.0]
    colors = ["#FF5722", "#4CAF50", "#2196F3"]

    bars = ax.bar(conditions, pass1s, color=colors, alpha=0.85)
    ax.set_ylabel("pass@1 (%)", fontsize=11)
    ax.set_title("RunBugRun: problem-id-leaked vs clean split", fontsize=12)
    for bar, p in zip(bars, pass1s):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{p:.1f}%", ha="center", va="bottom", fontsize=9)

    for ext in ("png", "pdf"):
        fig.savefig(FIGURES_DIR / f"fig_3_7_runbugrun_split.{ext}", bbox_inches="tight", dpi=150)
    plt.close(fig)
    print("  fig_3_7_runbugrun_split saved", flush=True)


def main() -> None:
    print("Generating thesis figures...", flush=True)
    fig_method_comparison()
    fig_compression_cliff()
    fig_training_metrics()
    fig_stratified()
    fig_identity_collapse()
    fig_contamination()
    fig_runbugrun_split()
    print(f"\nFigures written to: {FIGURES_DIR}", flush=True)


if __name__ == "__main__":
    main()
