# Method-selection guidance

*(To be incorporated as §4.2 of the Conclusion. Required by the topic statement as one of the three expected results: "recommendations on method choice depending on task requirements.")*

The framework developed in this work was applied to the methods enumerated in Chapter 1 §1.6 (PCC, ICAE, trivial truncation, two uncompressed baselines, two contamination probes). The recommendations below are grounded in the per-axis findings reported in Chapter 3 and are intended as practical guidance for practitioners selecting a context-compression method for their own work. They are not universal claims; they apply within the scope and limitations enumerated in §4.3.

## R1. Selecting a compression rate

For methods with rate as a hyperparameter (Phase 3a sweep results), the 4× → 16× cliff is sharp and survives multiple-comparison correction across the 30-cell sweep. **A practitioner who wants any non-trivial task performance should choose 4× as the upper rate. Rates of 16× and higher collapse to near-zero pass@1 on instruction-tuned-LLM code-repair benchmarks.** The 4× → 16× boundary is the practical operating range for current encoder-converter architectures of the type studied here; cliffs at the same magnitude are reported in adjacent literature on autoencoder-based methods. If a use case absolutely requires a higher rate, expect a substantial quality loss and consider whether a different approach (extractive compression, retrieval-style chunking) is more appropriate.

## R2. Whether Stage-2 SFT on bug-fix data is worth doing

Under the standard procedure used in this work (full fine-tuning of compressor and converter for one epoch, leaked-validation checkpoint selection), Stage-2 SFT on RunBugRun produces:

- An aggregate +1.2 pp gain over zero-shot on HumanEvalFix Python (not statistically significant; the gain is an averaging artifact across two opposite-direction effects).
- A −4.2 pp loss on non-truncated samples (where the architecture is not bottlenecked); a +8.8 pp gain on truncated samples (explained by identity-collapse occasionally coinciding with correct fixes).
- An ~80 pp jump in identity-collapse on out-of-distribution inputs (Stage-2 SFT'd PCC reproduces buggy code byte-for-byte on 89.4% of AssertionError failures; ICAE without any SFT shows 33.3% on the same denominator).

When the leaked-validation procedure is corrected (clean-val checkpoint selection on a problem-id-disjoint val set, retraining reported in §3.4 with all other hyperparameters held constant), the cross-method numbers are reported alongside the original. **For practitioners considering Stage-2 SFT, the recommendation is to defer it unless out-of-distribution identity-collapse is acceptable for the use case and the in-distribution gain is materially needed.** If SFT is chosen, the validation split MUST be problem-id-disjoint from train; row-shuffled splits over hierarchical data inflate apparent gains by an order of magnitude. The detailed comparison in §3.3 demonstrates a 27 pp drop (30% → 3%) between leaked and clean splits on the same checkpoint.

## R3. Trivial truncation as a default baseline

Whatever learned-compression method is being evaluated, a trivial-truncation baseline at the same rate must be included in the comparison. The findings in §3.4 show that on a contamination-affected benchmark, trivial truncation can outperform learned compression methods by 11–20 percentage points — not because truncation is better at the compression task, but because the surviving signature-stub triggers task-recall in the base LLM. **Practitioners reporting compression-method results should include the truncation-at-same-rate baseline as a sanity check.** A learned method that does not beat truncation on a given benchmark either (a) is not extracting more useful information than the first $⌈n/r⌉$ tokens, or (b) is being evaluated on a contaminated benchmark where the truncation baseline collapses to a task-recall trigger. Both interpretations are practically relevant.

## R4. Contamination probes before drawing conclusions on instruction-tuned base LLMs

The framework's contamination-probe protocol (feed signature + docstring only, measure pass@1) revealed that HumanEvalFix Python is task-level-memorized by Llama-3-8B-Instruct (free-generation pass@1 = 54.9%) but only moderately so by Mistral-7B-Instruct-v0.2 (22.6%). The cross-LLM gap of +32.3 pp survives Holm at p < 0.001. **For any compression-method comparison on a public-benchmark suite that may overlap with the base LLM's training data, the contamination probe must be run before treating pass@1 numbers as evidence of compression-quality differences.** A practitioner who reports "method X achieves 45% on HumanEvalFix Python with Llama-3" without the contamination probe is making an unfalsifiable claim: 45% may be 45% of bug-fix capability or it may be 45% of memorization recall.

## R5. Cross-base-LLM evaluation

The convergence of PCC zero-shot and ICAE zero-shot to exactly 14.0% pass@1 on HumanEvalFix Python at 4× compression — despite different architectures, different training procedures, and different base LLMs — suggests that base-LLM-specific effects can dominate method-specific differences in cross-method comparisons. **For practitioners selecting between compression methods, run the same protocol on at least two distinct base LLMs before concluding a method is better; the truncation gap on HumanEvalFix is 20.1 pp on Llama-3 and 11.0 pp on Mistral for what is structurally the same baseline,** an asymmetry that would mislead a single-base-LLM evaluation.

## R6. Selection by task requirement

The remaining axes (quality, compression ratio, computational efficiency) interact. The framework's §3.4.6 reports per-method numbers; selection guidance follows.

| Task requirement | Recommended method (and why) |
|---|---|
| Maximum task quality at any compression rate | Uncompressed Mistral (43.3% on HumanEvalFix), or uncompressed Llama-3 (45.1%, but contamination-bounded). No compression saves memory but loses ~20 pp on Llama-3. |
| Maximum compression at acceptable quality, in-distribution | PCC Stage-2 SFT'd (in-distribution, with the clean-val procedure of §3.4.5; ~3.0% absolute baseline on RunBugRun clean split — modest by absolute standards but matches uncompressed-Llama-3-with-stub-prompt at the same level). |
| Maximum cross-task transfer at fixed compression rate | Zero-shot prose-pretrained compressors (PCC zero-shot, ICAE zero-shot) — both at 14.0% on HumanEvalFix at 4×. Stage-2 SFT introduces identity-collapse and reduces cross-task transfer. |
| Avoidance of identity-collapse on OOD inputs | Trivial truncation (1.1–1.8% identity-collapse vs PCC SFT 73.8% overall) — at the cost of (a) accepting that any gain is task-recall-driven and (b) accepting full prefill cost on the kept tokens. |
| Low per-sample latency | Methods with smaller compressed-context: at 4×, all learned methods produce ~64 memory tokens which prefill faster than the full input; trivial truncation prefills the truncated text directly. Concrete numbers in §3.4.6. |
| Lowest peak VRAM | The method with the smallest compressor + decoder footprint at inference; the table in §3.4.6 gives the comparison. |

## Boundary statement

These recommendations apply to instruction-tuned base LLMs in the ~7B parameter range evaluated on Python code-repair benchmarks. They are not validated for: (a) substantially larger or smaller base LLMs; (b) code in languages other than Python beyond the parse-rate signal of §3.5; (c) tasks other than code repair (the QA reproduction in §3.1 is on prose, but methodological choices for QA may differ); (d) compression rates above 16×. A practitioner outside these boundaries should re-run the framework's protocol on their specific configuration before adopting any of R1–R6.

## A note on distribution-specificity

None of the recommendations above amount to "use method X to fix bugs in general." Recommendation R2 in particular is about a specific in-distribution / cross-distribution trade-off observed on a specific pair of distributions (RunBugRun training, HumanEvalFix cross-evaluation), and that trade-off may not hold on other pairs. A practitioner whose target distribution is meaningfully different from these (real-world Python bugs from production projects, multilingual non-Python bugs, security-critical bugs, etc.) should re-evaluate within the framework before trusting any of these recommendations. The L9 limitation discusses this in detail.
