# Context-Compression Evaluation Framework

A unified evaluation environment for context-representation compression methods
for language models, developed as part of an ITMO MSc thesis on
comparative analysis of compression approaches for RAG and code-repair tasks.

## What this is

Two deliverables in one repository:

**A — Evaluation framework.** A small library of task-agnostic,
method-agnostic abstractions (`framework/`) that a third party can use to
evaluate their own compression method against any task, under the same
experimental conditions used in the thesis.

**B — Reproduction artifacts.** The complete set of code, sliced data, JSONL
outputs, summary statistics, figures, and the thesis document itself.

## Contribution summary

- **Framework artifact:** `CompressionMethod` / `Task` / `make_eval_set` /
  `Runner` interfaces with declarative stratification and a statistical
  utility suite (Wilson, Newcombe, Holm–Bonferroni, cluster bootstrap).
- **Empirical findings:** Truncation at 4× outperforms all learned
  compression methods by 11–20 pp on HumanEvalFix Python; Stage-2 SFT
  introduces identity-collapse (73.8% on PCC SFT); Llama-3 shows 54.9%
  contamination pass@1; RunBugRun row-shuffled split inflates pass@1 by ~27 pp.
- **Method-selection recommendations (R1–R6):** See
  `applications/methods/README.md` and `thesis/sections/recommendations.md`.

## Repository tour

| Directory | Contents |
|---|---|
| `framework/` | Task-agnostic evaluation interfaces and statistical utilities |
| `applications/` | Method implementations (PCC, ICAE, truncation, uncompressed) and task implementations (HumanEvalFix, RunBugRun, FineWeb, QA) |
| `experiments/` | Thin orchestrators — one script per content topic |
| `analysis/` | Post-processing: statistics, stratification, failure analysis, figures |
| `data/` | Committed dataset slices and provenance records |
| `results/` | JSONL outputs, summary statistics, figures |
| `checkpoints/` | HF Hub URLs for the two released SFT checkpoints |
| `thesis/` | Thesis document (RU + EN, PDF + Markdown) |

## Reading paths

| I want to… | Start here |
|---|---|
| Evaluate my own compression method | [`framework/README.md`](framework/README.md) |
| Verify a number from the thesis | [`results/README.md`](results/README.md) |
| Reproduce the experiments end to end | [`REPRODUCE.md`](REPRODUCE.md) |

## Citation

```bibtex
@mastersthesis{smal2026context,
  author  = {Смаль, Д. А.},
  title   = {Исследование и сравнительный анализ методов сжатия контекстных представлений для языковых моделей},
  school  = {ITMO University},
  year    = {2026},
  note    = {English title: Comparative analysis of context-representation compression methods for language models},
}
```

## License

Code: MIT. Thesis prose and figures: CC-BY-4.0.
