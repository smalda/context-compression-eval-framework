# Experiments

Thin orchestrators — each script wires together a `CompressionMethod`, a `Task`,
and the framework `Runner`. Script names encode what they measure.

| Script | What it measures | Key result |
|---|---|---|
| `qa_reproduction.py` | QA F1/EM on NQ, TriviaQA, HotpotQA, 2WikiMultihopQA | PCC zero-shot QA baselines |
| `compression_rate_sweep.py` | Pass@1 vs rate (1×–16×) × 6 prompt modes | Sharp 4×→16× cliff |
| `cross_method_comparison.py` | All 7 methods on HumanEvalFix Python (n=164) | Truncation +11–20 pp over learned |
| `in_distribution_evaluation.py` | Clean-split RunBugRun (problem-id-disjoint) | 3.0% SFT vs 30.0% leaked |
| `checkpoint_sensitivity.py` | Pass@1 vs training step, both procedures | Peak at step 3100 / 2900 |
| `compute_efficiency.py` | Latency, VRAM, throughput per method | PCC 2–4× slower than uncompressed |
| `multilingual_evaluation.py` | HumanEvalFix JS/Java/Go/C++ | JS collapses 43.9%→1.2% after SFT |
| `prose_capability_probe.py` | FineWeb reconstruction after code SFT | Prose degradation from SFT |
| `contamination_probe.py` | Pass@1 with signature-only (no buggy body) | Llama-3 54.9%, Mistral 22.6% |
| `truncation_sanity_controls.py` | Truncation baseline correctness checks | Control pass |

## End-to-end reproduction

```bash
bash experiments/reproduce_all.sh   # ~30h total
bash experiments/reproduce_quick.sh  # ~6h eval-only (uses released checkpoints)
```

See `REPRODUCE.md` for environment requirements and step-by-step details.
