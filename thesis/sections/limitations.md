# Limitations

*(To be incorporated at the end of Chapter 3 or beginning of Conclusion — per SKILL antipattern guidance, "attack first" rather than waiting for the committee to surface these.)*

This work has six explicit limitations that the author surfaces before the committee identifies them. Each is stated with its consequence for the thesis claims and, where relevant, the smallest experiment that would resolve it.

## L1. Sample size and minimum detectable effect

All HumanEvalFix results use n = 164; all RunBugRun clean-split results use n = 200 (with 134 unique problem_ids). Under α = 0.05 / β = 0.20 power calculation for difference of independent proportions, the minimum detectable effect (MDE) is approximately:

- 10–13 pp on HumanEvalFix (n=164 per condition)
- 8–11 pp on RunBugRun clean split (n=200, effective n_clusters≈134 for cluster-corrected CIs)

**Consequence.** Any aggregate difference smaller than the MDE — for example, the +1.2 pp aggregate PCC SFT vs. zero-shot gap, or the +3.0 pp PCC SFT vs. zero-shot gap on RunBugRun clean split — cannot be claimed as statistically significant under our family-wise (Holm) correction even when Wilson CIs for the individual proportions are disjoint. Where the thesis states such differences, the wording is "marginal" or "directional" rather than "significant." The qualitative finding (identity-collapse, +52.4 pp on common denominator) is far above any plausible MDE and is unaffected.

**Resolution.** A larger eval set (n ≥ 500 per condition) would push the MDE below 5 pp; constructing such an eval set on an uncontaminated benchmark is future work.

## L2. Base-LLM confound in the cross-method comparison

PCC's frozen decoder is Llama-3-8B-Instruct; ICAE's frozen decoder is Mistral-7B-Instruct-v0.2. The convergence of PCC zero-shot and ICAE zero-shot to identical 14.0% pass@1 is striking, but a fully apples-to-apples comparison would require either method on both base LLMs.

**Consequence.** The thesis claim "two compression methods at 4× converge to the same pass@1 regardless of architecture *or base LLM*" overstates what the evidence shows; the honest claim is "two compression methods at 4× converge to the same pass@1 — but their base LLMs differ, so we cannot fully disentangle architecture from base." The rate-induced-ceiling interpretation remains the simplest account, but a base-LLM-specific effect cannot be ruled out without the corresponding ablation.

**Resolution.** Two ablations would close the gap: (i) re-train ICAE on Llama-3-8B-Instruct ("L3ICAE" — exists as a variant in the 500xCompressor repository but the LoRA weights are gated and could not be obtained for this work); (ii) port PCC's encoder+converter to a Mistral decoder. Either takes ~1 week of GPU time and is deferred to a follow-up.

## L3. Single-method depth vs. multi-method breadth

PCC is studied at depth (rate sweep, prompt sweep, Stage-2 SFT, in-distribution + OOD evaluation, multilingual, prose-capability probe). ICAE is studied at one rate (4×) and one training state (zero-shot). Truncation is studied as a baseline only. The multi-method × multi-training-state × multi-rate matrix is sparse.

**Consequence.** Findings that emerge from the single-method depth on PCC — identity-collapse, the 4× → 16× cliff, the multi-segment truncation ceiling — may or may not generalize to other compression families.

**Resolution.** A symmetric study would require Stage-2-SFT'ing ICAE on RunBugRun and re-running the full Phase 3a/3b protocol, then doing the same for at least one additional method (500xCompressor or AutoCompressor). Approximately 3 weeks of GPU + engineering time.

## L4. OOD axis confound (problem distribution vs. task format)

The OOD eval (HumanEvalFix Python) differs from the training distribution (RunBugRun) on BOTH (a) problem distribution (educational `def`-style functions vs. contest stdin/stdout solutions) and (b) task format (signature + docstring + buggy body vs. natural-language prompt + buggy code). The "OOD failure" of Stage-2 SFT cannot be cleanly attributed to one axis.

**Consequence.** The identity-collapse observed on HumanEvalFix may reflect *task-format* OOD (the model was never SFT'd on `def`-style functions) rather than *problem-distribution* OOD (different problem types). These two have different implications for follow-up work.

**Resolution.** A third eval dataset that varies *only* the problem distribution while preserving the task format — for example, BugsInPy (real Python bugs from production projects, in `def` style) — would disentangle the two axes. BugsInPy was identified as the natural follow-up benchmark but was not run in this work for time reasons.

## L5. Benchmark contamination

HumanEvalFix Python is task-level-contaminated for both base LLMs evaluated here, with the contamination level differing significantly between them (Llama-3 free-generation pass@1 = 54.9%; Mistral free-generation pass@1 = 22.6%; cross-LLM gap = +32.3 pp at p_holm < 0.001). Any pass@1 above the free-generation ceiling reflects task-recognition triggers rather than genuine bug-fix capability.

**Consequence.** Truncation @ 4× outperforms learned compression by 11–20 pp on HumanEvalFix not because truncation is *better at the compression task* but because truncation preserves the signature, which is sufficient to trigger task-recall on this contaminated benchmark. This is reported as a finding (§3.4.0) but it limits the inferential value of HumanEvalFix for compression evaluation — a fundamentally cleaner evaluation would require an uncontaminated code-repair benchmark.

**Resolution.** A post-LLM-training-cutoff benchmark — for example, hand-curated bugs from open-source projects after the Llama-3 / Mistral training-data cutoff — would provide a contamination-free reference. Construction of such a benchmark is a research project in its own right and is left to follow-up work.

## L6. Single random seed for all decoding

All evaluations use greedy decoding (`do_sample=False`) — there is no temperature or top-p sampling, no nucleus sampling, no resampling for pass@k > 1. This gives deterministic pass@1 for fair cross-method comparison but understates the population of possible LLM outputs.

**Consequence.** Numbers reported here are pass@1 under deterministic greedy decoding. A method that produces a wider distribution of correct candidates under sampling (i.e., better pass@k) could appear worse here than its true sampled-evaluation peer. This is a deliberate methodological choice for cross-method comparability but should be noted.

**Resolution.** A complementary sampled evaluation (e.g., pass@10 with temperature 0.8, n_samples = 10 per task) would surface any pass@k-vs-pass@1 ranking inversions across methods. Approximately 10× the inference time; not run in this work.

## L7. Limited base-model coverage

Only two base LLMs are evaluated (Llama-3-8B-Instruct and Mistral-7B-Instruct-v0.2). Larger models (Llama-3-70B, Mixtral, Claude, GPT-4) and smaller models (1B-class) are not studied. The contamination asymmetry observed here may not generalize — a model with even more code training data might show even higher free-generation pass@1; a model with less might show lower.

**Consequence.** Quantitative claims about contamination magnitude are model-specific. Qualitative claims (contamination exists; truncation triggers it; learned compression destroys the trigger) are likely robust but require broader-base evaluation for full confidence.

**Resolution.** Re-running the contamination probe on at least one additional model class (e.g., a Llama-3-70B variant) would extend the cross-LLM claim; not run for compute reasons.

## L8. Training-procedure dependence of SFT findings

The Stage-2 SFT checkpoint reported in the main text was selected by `load_best_model_at_end=True` against an in-training validation set that audit F01 showed to be problem-id-leaked (199 of 200 Python validation rows shared `problem_id` with train). The HF Trainer's checkpoint selection was therefore guided by a metric that rewarded memorization of problem-canonical solutions rather than generalization. The in-training PassAtOneCallback ran on the same leaked split.

This makes SFT-failure findings procedure-dependent in principle. We address this concern in two ways: (i) by running a five-checkpoint sensitivity study across the saved checkpoints at steps 2800, 2900, 3000, 3100, 3125 to estimate how identity-collapse and pass@1 vary across training steps under the original procedure; and (ii) by re-training Stage-2 SFT with a problem-id-disjoint validation set ($n = 1{,}945$ rows including 262 Python, no `problem_id` overlap with the 50K train) so that checkpoint selection follows an honest val signal. Results from both interventions are reported in Chapter 3.

What we deliberately did NOT change in the retraining: the learning rate (5e-5 cosine), the warmup (200 steps), the batch size (4 × 4 grad-accum = 16 effective), the optimizer, the segment length, the prompt format (still `G_assistant_stub`), and the random seed (42). Only the validation set used for `load_best_model_at_end` and for the PassAtOneCallback was changed. This isolates the val-leak factor as cleanly as our compute budget allows.

The findings that remain valid regardless of this concern are listed in the section below.

## L9. Distribution-specificity of all SFT capability claims

The phrasing "trained the model to fix bugs" — without further qualification — is a category error. There is no procedure-free, distribution-free notion of "bug-fix capability"; every supervised-training run produces a model whose capability is measurable only **against a specific evaluation distribution**, and the model that emerges learns the bug distribution of its training data.

Our Stage-2 SFT trained on a competitive-programming corpus (RunBugRun, filtered to natural-language distribution). The bugs in that corpus are concentrated in a few patterns characteristic of contest submissions: off-by-one errors in iteration, wrong comparators (`<` vs `<=`), missed edge cases (empty input, single element), I/O parsing mistakes, integer overflow in specific languages. The canonical fixes converge across users solving the same problem. **None of these properties are universal to "bugs."** Real-world bugs in production codebases — race conditions, configuration errors, missing exception handlers, dependency mismatches — are not in this training distribution.

The thesis therefore reports two measurements, both of which describe the model's bug-fix capability on specific distributions, neither of which is a universal claim:

- **In-distribution** (RunBugRun Python clean split, problem-id-disjoint from training): pass@1 = 3.0% [1.4, 6.4]. This is the *in-distribution* generalization rate, excluding the problem-canonical-solution memorization that inflated the leaked-split number to 30.0%.
- **Cross-distribution** (HumanEvalFix Python): pass@1 = 15.2% [10.5, 21.5]. This does not exceed the zero-shot PCC baseline of 14.0% (95% CIs overlap; p_holm not significant). Cross-distribution transfer from RunBugRun-style problems to HumanEvalFix-style problems is therefore not detectable in our experiments.

Together these numbers say: the model learned the bug distribution of competitive-programming submissions to a modest degree (3.0% genuine generalization within that distribution), and the learning does not transfer to a meaningfully different bug distribution (HumanEvalFix). The thesis makes no claim about "general bug-fixing capability" because no claim of that kind can be supported by any finite-data SFT procedure on its own. The honest scientific statement is the pair of distribution-specific numbers, accompanied by their evaluation conditions.

This is not a limitation of our work specifically — it is a general property of supervised learning that the published literature frequently obscures by reporting only in-distribution numbers without explicit cross-distribution accompaniment. One purpose of the framework's standardized cross-distribution evaluation is to make this distribution-specificity visible by structure: every method evaluated through the framework must be reported on at least two distributions when both are available, and the cross-distribution gap is a first-class output of the evaluation.

## What none of these limitations affect

The identity-collapse finding (PCC SFT 89.4% within AssertionError vs. ICAE 33.3% vs. PCC zero-shot 10.0%, all p_holm < 0.001) is robust to limitations L1–L7. Its dependence on L8 (training-procedure choice) is the subject of the sensitivity and retraining experiments described above; the result with the retrained model is the version cited in the main text of Chapter 3.

The 4× → 16× compression cliff (Phase 3a) is similarly robust: the effect is large (~5× drop in pass@1 between adjacent rates), survives Holm correction across the 30-cell sweep, and is independent of dataset contamination because the contamination affects all rates equally. Phase 3a uses zero-shot PCC, so L8 does not apply.

The F08 contamination probe results (Llama-3 free-generation 54.9%; Mistral free-generation 22.6%) are properties of the base LLMs and the benchmark, not of any compression method we trained. L8 does not apply.

The cross-method 14.0% convergence of PCC zero-shot and ICAE zero-shot at 4× compression is across zero-shot methods; L8 does not apply.
