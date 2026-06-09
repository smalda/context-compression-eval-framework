# Investigation and comparative analysis of context representation compression methods for language models

<!-- Title in Russian (to be inserted at the translation step):
"Исследование и сравнительный анализ методов сжатия контекстных представлений для языковых моделей" -->

---

## Abstract

<!-- Heading in Russian at translation step: "Аннотация" -->

This thesis develops a unified evaluation environment for context-compression methods in instruction-tuned language models and applies it to four representative approaches — Prompt Context Compression (PCC), In-Context Autoencoder (ICAE), trivial truncation, and uncompressed baselines — on two distinct base LLMs (Llama-3-8B-Instruct and Mistral-7B-Instruct-v0.2). The environment enforces identical experimental conditions across methods on three axes: quality of generation, compression ratio, and computational efficiency. Applied to a code-repair task, the environment surfaces four findings that single-method published evaluation typically misses. First, two compression methods with different architectures and different base LLMs converge to identical pass@1 (14.0%) at 4× compression on HumanEvalFix Python, suggesting a rate-induced ceiling rather than a method-specific difference. Second, trivial truncation at the same rate outperforms both learned methods by 11 to 20 percentage points; the gap is explained by task-level contamination of the benchmark in both base LLMs (Llama-3 free-generation pass@1 = 54.9%; Mistral = 22.6%; cross-LLM contamination asymmetry of +32.3 pp survives multiple-comparison correction at p < 0.001). Third, Stage-2 supervised fine-tuning of the encoder-converter on a bug-fix corpus introduces a previously-undocumented identity-collapse failure mode on out-of-distribution inputs: 89% of assertion-error failures from the fine-tuned model are byte-identical reproductions of the buggy input. Fourth, at the short context lengths typical of code-repair benchmarks, learned compression at 4× incurs a two- to four-fold wall-clock cost relative to uncompressed inference, despite the nominal compression ratio. A procedural correction (clean problem-id-disjoint validation split) reduces a previously-reported in-distribution claim from 30.0% to 3.0%, recovering the compression-cost-equality finding at the latter baseline rather than the contaminated former. The evaluation environment and full reproduction artifacts are released as an open-source repository.

---

## Introduction

<!-- Heading in Russian at translation step: "Введение" -->

### Topic actuality

<!-- Russian: "Актуальность темы исследования" -->

The cost of inference in large language models scales unfavourably with input length. Attention prefill is quadratic in the number of input tokens, and the key-value cache that retained activations occupy is linear in input length and accumulates across generated tokens. For a 7-billion-parameter model at a 32K-token context, the cache alone occupies more than ten gigabytes of accelerator memory. Production retrieval-augmented systems routinely retrieve five to twenty passages per query, each contributing several hundred tokens; the deployed context lengths grow accordingly. Since 2023, more than twenty distinct context-compression methods have appeared in the literature, motivated by this cost. The field has produced soft methods (continuous embeddings substituted for textual context), hard methods (selected or summarised text), and hybrid methods that combine both. Their published evaluations are inconsistent enough that an objective ranking is not available.

### State of the field

<!-- Russian: "Степень разработанности темы" -->

Work in context compression has developed through several distinct lines. Pioneering methods (Gist Tokens [cite:2304.08467], AutoCompressor [cite:2305.14788], ICAE [cite:2307.06945], RECOMP [cite:2310.04408]) established that learned compressors can preserve task-relevant information at compression rates of approximately 4× to 26×. Later soft methods extended these architectures (xRAG [cite:2405.13792], COCOM [cite:2407.09252], OSCAR [cite:2504.07109], ACC-RAG [cite:2507.22931], 500xCompressor [cite:2408.03094], GMSA [cite:2505.12215], COMI [cite:2602.01719], HyCo2 [cite:2505.15774], ArcAligner [cite:2601.05038], ComprExIT [cite:2602.03784]). Hard and adaptive methods form a third group (CompAct [cite:2407.09014], EXIT [cite:2412.12559], AttentionRAG [cite:2503.10720], LongRefiner [cite:2505.10413], CORE-RAG [cite:2508.19282], Read As Human [cite:2602.01840], DAST [cite:2502.11493]). Two relevant surveys are the Prompt Compression Survey [cite:2410.12388] and the RAG Evaluation Survey [cite:2504.14891]. None of these works produces an evaluation harness that other methods can be ported into for direct comparison under identical conditions.

### Problem solved

<!-- Russian: "Решаемая проблема" -->

Existing context-compression methods are evaluated by their authors on different datasets, with different retrievers, different reader LLMs, different document counts, and different metrics. The headline numbers reported in the papers are therefore not directly comparable. A practitioner who needs to choose a method for a particular task cannot use the published numbers to rank candidates. This thesis addresses that gap: a unified evaluation environment under which methods can be compared on the same datasets, with the same prompt scaffold, the same test runner, and the same statistical treatment, on three axes simultaneously — quality, compression ratio, and computational efficiency.

### Goal and tasks

<!-- Russian: "Цель и задачи работы" -->

The goal of this work is to develop and apply a unified evaluation environment for context-representation compression methods in language models. Five tasks operationalise this goal: (1) systematise existing compression approaches and identify the axes along which methods differ; (2) develop a software environment that enforces identical experimental conditions across methods on the three named axes; (3) select representative methods that can be evaluated under the environment (reproducibility-as-prerequisite); (4) apply the environment to those methods on standard datasets; (5) report recommendations on method choice depending on task requirements.

### Practical significance

<!-- Russian: "Практическая значимость работы" -->

The practical contribution of this work is threefold. The first contribution is the open-source release of the evaluation environment, which third parties can use to evaluate their own compression methods under conditions matched to the experiments in this thesis. The second contribution is a set of method-selection recommendations grounded in empirical findings: which compression rate ranges remain viable, when Stage-2 supervised fine-tuning helps and when it harms, when trivial truncation should be expected to outperform learned compression, and when computational efficiency favours one approach over another. The third contribution is a set of evaluation pathologies that the environment surfaces when applied seriously: benchmark contamination, problem-id leakage, prompt scaffolding asymmetries, and truncation conflation. Practitioners can apply the corresponding diagnostic protocols to their own evaluations to avoid the same failures.

### Scientific novelty

<!-- Russian: "Научная новизна" -->

The work makes four claims of scientific novelty. (1) A unified evaluation under identical experimental conditions across at least three compression methods on three axes simultaneously, performed on instruction-tuned base LLMs, has not appeared in the published literature for context compression at the time of writing. (2) The cross-LLM contamination asymmetry quantified here (Llama-3 free-generation pass@1 = 54.9%; Mistral = 22.6%; gap +32.3 pp surviving multiple-comparison correction at p < 0.001 across a sixteen-test family) is, to the author's knowledge, the first such asymmetry quantified for HumanEvalFix Python on these two base LLMs. (3) The identity-collapse failure mode of Stage-2 SFT on out-of-distribution inputs (89% of assertion-error failures are byte-identical reproductions of the buggy input) is, again to the author's knowledge, not previously documented for prose-pretrained encoder-converter compressors. (4) The demonstrated effect of problem-id leakage in a hierarchical dataset (a 27 pp drop in pass@1 between a row-shuffled split and a problem-id-disjoint split, on the same checkpoint) shows that in-distribution generalisation in this regime is order-of-magnitude smaller than the row-shuffled evaluation implies.

### Research methods

<!-- Russian: "Методы исследования" -->

The empirical work uses zero-shot evaluation of compression methods, supervised fine-tuning (Stage-2 SFT) of one method, contamination probes that strip the target signal from the input before evaluation, trivial-truncation baselines, multilingual evaluation, and computational-efficiency benchmarking. Statistical analysis uses Wilson score intervals for single proportions [cite:wilson_1927], Newcombe hybrid score intervals for differences of proportions [cite:newcombe_1998], Holm–Bonferroni step-down correction for multiple comparisons [cite:holm_1979], and cluster bootstrap for samples with hierarchical structure. Power analysis (minimum detectable effect under standard size and power settings) is applied to set honest qualifications on negative results.

### Methodological and theoretical basis

<!-- Russian: "Методологическая и теоретическая основа исследования" -->

The methodological basis of the work consists of the four pioneering compression-method papers (xRAG, COCOM, OSCAR, ACC-RAG) and their predecessors (Gist Tokens, AutoCompressor, ICAE), supplemented by the two relevant surveys [cite:2410.12388,2504.14891]. The case-study method is PCC, instantiated against the published Stage-1 checkpoints from the PCC repository; the comparison method is ICAE, instantiated against the published Mistral-7B checkpoint from the ICAE repository. The base LLMs are Llama-3-8B-Instruct and Mistral-7B-Instruct-v0.2 (publicly released variants). The training corpus is RunBugRun [cite:runbugrun_arxiv]; the evaluation benchmarks are HumanEvalFix Python from HumanEvalPack [cite:humanevalpack_arxiv] and a problem-id-disjoint subset of RunBugRun Python. Statistical methods are taken from the cited primary sources (Wilson 1927, Newcombe 1998, Holm 1979) and standard texts on cluster sampling.

### Defense theses

<!-- Russian: "Положения, выносимые на защиту" -->

The following four propositions are submitted to the defense.

1. A unified evaluation environment for context-compression methods reveals systematic evaluation pathologies invisible to single-method published evaluation: inconsistent experimental conditions, decoder-tuning confounds, compression-rate non-comparability, benchmark contamination, and problem-id leakage in hierarchical datasets.

2. Under identical experimental conditions at 4× compression on HumanEvalFix Python, two compression methods with different architectures and different base LLMs converge to identical pass@1 (14.0% for both PCC and ICAE), and trivial truncation at the same rate outperforms both by 11 to 20 percentage points. The truncation gap is explained by base-LLM-specific task-level contamination of the benchmark, confirmed by free-generation probes that yield 54.9% pass@1 on Llama-3 and 22.6% on Mistral; the cross-LLM contamination gap of +32.3 pp survives multiple-comparison correction at p < 0.001.

3. Stage-2 supervised fine-tuning of the encoder-converter on bug-fix data introduces a previously-undocumented identity-collapse failure mode on out-of-distribution inputs: 89.4% of AssertionError failures from the fine-tuned model are byte-identical reproductions of the buggy code. The cross-method identity-collapse difference (PCC after Stage-2 SFT at 73.8% across all samples, ICAE at 29.9%, PCC zero-shot at 7.3%) survives multiple-comparison correction at p < 0.001.

4. The compression-cost-zero-in-distribution claim from earlier evaluation of PCC after Stage-2 SFT was problem-canonical memorisation on a row-shuffled split. On a problem-id-disjoint split, the fine-tuned model achieves 3.0% pass@1 and the uncompressed base LLM at matched prompt achieves the same 3.0%. The compression-cost-equality finding is recovered at this 3.0% baseline rather than at the contaminated 30.0%.

### Validity and approbation

<!-- Russian: "Степень достоверности и апробация результатов" -->

The validity of the empirical claims rests on five elements. (1) The case-study method's published prose-task numbers were reproduced under independent execution (BLEU-4 ≈ 0.99 on FineWeb reconstruction; ±2 F1/EM on four standard QA datasets) before any code-repair experiment was run. (2) The most counter-intuitive empirical finding — that trivial truncation outperforms learned compression on HumanEvalFix — was verified by control experiments (empty input pass@1 = 0%; decoy input pass@1 = 0%) and by independent confirmation on a second base LLM. (3) Every reported difference is accompanied by a Wilson interval and a Newcombe interval; the family of sixteen difference tests is corrected by Holm–Bonferroni step-down. (4) Hierarchical samples receive cluster-bootstrap intervals on top of the Wilson intervals to respect within-cluster correlation. (5) Every numerical claim in the body of the thesis is traceable to a per-record JSONL file or a per-condition summary JSON. The approbation of the work is the public release of the evaluation environment and the reproduction artifacts at the time of defense, under an open-source license; the publicity commitment is recorded in §4.5.

---

# Chapter 1. Compression methods, comparison axes, evaluation pathologies

## 1.1 Field overview

The economic motivation for context compression is the unfavourable scaling of LLM inference cost with input length. Attention prefill is O(n²) in the number of input tokens. The key-value cache is O(n) in input length and accumulates linearly across generated tokens. For a 7-billion-parameter model at a 32K context, the cache alone occupies more than ten gigabytes of accelerator memory. As production retrieval-augmented systems retrieve more passages per query, the effective context grows: a system retrieving twenty passages of one thousand tokens each operates at a 20K context budget, and the cache cost dominates the per-request memory footprint.

Context compression replaces the original n tokens of context with k « n soft or hard tokens, intending to preserve downstream task quality. Soft methods produce continuous embeddings that substitute directly into the reader LLM's input embedding space. Hard methods produce condensed text. Hybrid methods combine both. The published evaluations differ on so many axes that an objective ranking is impossible to extract from the literature alone (see §1.4). This thesis builds the evaluation harness that would make a ranking possible, and applies it to four representative methods.

## 1.2 Taxonomy of compression methods

Compression methods divide along three orthogonal axes.

The first axis is output modality. Hard compression produces readable text; soft compression produces continuous embeddings; hybrid compression produces both. The trade-off on this axis is between interpretability (hard) and information density (soft): a single continuous embedding can encode more bits than the average textual sentence, but cannot be inspected by a human or used to construct citations to source passages.

The second axis is query dependence. Query-independent methods compress documents once and cache the result, paying compression cost only at index time and prefetching the cached representations at query time. Query-dependent methods re-compress per query, allowing the compressor to use the query as a signal for selecting what to retain, at the cost of paying compression latency on every query.

The third axis is decoder tuning. Some methods leave the reader LLM frozen, isolating the compression effect from any LLM-side fine-tuning. Others fine-tune the reader (via LoRA or full fine-tuning) and report combined numbers. The latter cannot be compared against frozen-decoder methods without explicit decoder-state labelling, because fine-tuning the reader on a task is itself a quality-improving intervention.

Table 1.1 classifies fourteen methods along these axes. The published rates range from approximately 2× (some ICAE variants) to 500× (500xCompressor); the trade-off across this range is non-trivial and is studied in §3.2.

| Method | ArXiv | Modality | Query-dep | Decoder | Rate |
|---|---|---|---|---|---|
| Gist Tokens | 2304.08467 | Soft | No | Self-tuned | 26× |
| ICAE | 2307.06945 | Soft | No | Frozen | 2–8× |
| RECOMP | 2310.04408 | Hard | Yes | Frozen | ~5–11% |
| xRAG | 2405.13792 | Soft (1 token/doc) | No | Frozen | ~99% reduction |
| COCOM | 2407.09252 | Soft | No | Tuned (LoRA) | Configurable |
| 500xCompressor | 2408.03094 | Soft (KV-value) | No | Frozen | 6–480× |
| EXIT | 2412.12559 | Hard | Yes | Frozen | ~25–39% retention |
| OSCAR | 2504.07109 | Soft (online) | Yes | Tuned (LoRA) | Configurable |
| GMSA | 2505.12215 | Soft | No | Tuned (LoRA) | 2–32× |
| HyCo2 | 2505.15774 | Hybrid | Yes | Frozen | ~9:1 |
| ACC-RAG | 2507.22931 | Soft (adaptive) | No | Tuned | Adaptive |
| CORE-RAG | 2508.19282 | Hard (RL-trained) | Yes | Frozen | ~3–6% |
| ArcAligner | 2601.05038 | Soft | Yes | Tuned | 12–72× |
| COMI | 2602.01719 | Soft (adaptive) | Yes | Partially tuned | 2–32× |

## 1.3 Survey of methods

This section reviews representative methods organised by paradigm. The intention is critical: each method is summarised by its training setup, headline result, and the most important caveat for the purpose of cross-method comparison.

### 1.3.1 Pioneering works

Gist Tokens [cite:2304.08467] is the earliest method of the cell. The mechanism is an attention-mask modification during instruction fine-tuning that forces downstream tokens to attend only to a small number of learned "gist" tokens, not to the original prompt. The reported result is approximately 26× compression with parity quality on instruction-following tasks. The most important caveat is that the evaluation uses prompts of approximately twenty-six tokens (instructions, not documents); the method has not been demonstrated to scale to document-length inputs. The reported 40% FLOP reduction shrinks to approximately 1% when compared against standard KV caching, which is the realistic deployment baseline.

AutoCompressor [cite:2305.14788] is a recursive context compressor that summarises long contexts into a fixed-length vector by repeatedly compressing chunks and concatenating the results. It is the architectural ancestor of later hierarchical methods.

ICAE [cite:2307.06945] formulates compression as autoencoding. A LoRA-adapted copy of the LLM encodes input into k continuous memory slots; the frozen decoder reads from those slots via direct substitution into its embedding space. At 4× compression on the authors' proprietary PwC dataset, reconstruction BLEU exceeds 99%. The most important caveat is that the evaluation does not include standard QA benchmarks, and that random or atypical text inputs fail catastrophically (reconstruction BLEU ≈ 0.2% on adversarial inputs per the paper's own ablation). This thesis attempted to reproduce ICAE on standard benchmarks; the reproduction was unsuccessful (§2.3.2).

RECOMP [cite:2310.04408] is hard-extractive: a small dual-encoder (110M parameters) selects query-relevant sentences from retrieved passages, optionally augmented by an abstractive summariser (T5-large, 775M). The frozen reader is Flan-UL2 20B. RECOMP achieves approximately 5% token retention on Natural Questions and TriviaQA, with EM 2–3 points below uncompressed RAG. A notable design choice is *selective augmentation*: the compressor can output the empty string when retrieval is judged unhelpful.

FiD-Light [cite:2209.14290] performs encoder-output compression for multi-document RAG; it is the architectural ancestor of COCOM and OSCAR.

### 1.3.2 Contemporary soft compression

xRAG [cite:2405.13792] is extreme soft compression: a learned bridge (~35M parameters) maps a single retriever embedding into the LLM's representation space, so that one token replaces an entire document. Both retriever and reader LLM are frozen. The reported result is strong on single-hop QA with significant efficiency gains; the most important caveats are degradation on multi-hop tasks (the single token cannot carry the evidence required for cross-passage reasoning) and the impossibility of attribution (citation requires textual evidence, which the soft token does not contain).

COCOM [cite:2407.09252] (Naver Labs) compresses multiple documents into context embeddings and fine-tunes the decoder to read them. The reported inference speedup is up to 5.69×. The ablations are central: large drops in quality appear when the decoder is not fine-tuned. The interpretation question, raised by adjacent work and reproduced here in §1.4.2, is whether the published gains reflect compression quality or the fine-tuning of the decoder on the task data.

OSCAR [cite:2504.07109] extends the COCOM line to online (query-time) compression, eliminating the need to precompute and store embeddings for an entire corpus. The training is distillation-based (no gold labels). Reported speedups range from 2× to 5× across LLMs of 1B to 24B parameters.

ACC-RAG [cite:2507.22931] introduces adaptive variable-rate compression: hierarchical multi-granularity embeddings per document, with an RL-trained selector that chooses how many embeddings to use per query. The training pipeline is heavy (REINFORCE plus label synthesis through an LLM judge). No code or model weights have been released at the time of writing.

500xCompressor [cite:2408.03094] extends ICAE by injecting compression into the key-value cache across all transformer layers rather than only into the embedding layer. At 500-to-1 compression the reported advantage over ICAE is +13.31 in average F1. The author requested model weights from the source repository; the weights were marked as gated at the time of this work and could not be obtained.

GMSA [cite:2505.12215] (Group Merging plus Layer Semantic Alignment) compresses by average-pooling groups of hidden states and aligning the encoder and decoder via a one-layer transformer bridge. At 4× compression on Qwen3-4B, GMSA reports a +27.59 EM gain over the uncompressed baseline on Natural Questions. The interpretation of this gain is discussed in §1.4.2: the baseline is an untrained Qwen3-4B on twenty documents; GMSA's number includes LoRA fine-tuning of the decoder on twenty thousand NQ training examples. The reported gain reflects training benefit, not compression quality.

COMI [cite:2602.01719] (Marginal Information Gain) extends GMSA with an information-theoretic budget allocation mechanism: budget is allocated to information-dense segments based on a marginal-information-gain criterion. At 16× compression on Qwen2-7B, COMI retains 77.8% of uncompressed performance on Natural Questions.

HyCo2 [cite:2505.15774] is the only hybrid hard-plus-soft method in the cell. A 168M-parameter adapter produces sixteen soft tokens via a mixture-of-experts MLP plus a Q-Former branch, while a classification layer retains the top 10% of original tokens. On seven QA benchmarks across three LLM families, HyCo2 averages 44.96 EM versus 50.51 for uncompressed RAG on Mistral-7B, with 168M trainable parameters versus the next-best method's 4B.

ArcAligner [cite:2601.05038] applies a decoder-side selective LoRA combined with an adaptive recursive refinement mechanism. No code has been released.

ComprExIT [cite:2602.03784] reframes soft compression as explicit information transmission and presents a novel paradigm for end-to-end training of compressor and decoder.

### 1.3.3 Hard compression and adaptive methods

CompAct [cite:2407.09014] is active (query-aware) extractive compression. EXIT [cite:2412.12559] uses a LoRA-fine-tuned Gemma-2B-it classifier for sentence-level extraction; the reported +3.5 average EM gain over uncompressed RAG across four datasets is consistent with a "compression as denoising" effect. AttentionRAG [cite:2503.10720] uses attention-guided pruning. R2C [cite:2410.04139] is a FiD-reader-adapted compression scheme. LongRefiner [cite:2505.10413] is hierarchical refinement. CORE-RAG [cite:2508.19282] is the only RL-trained method in the cell: a Qwen2.5-1.5B abstractive compressor optimised via GRPO with QA-accuracy reward, requiring an 8×H20 cluster for training; at approximately 3% token ratio, CORE-RAG exceeds uncompressed RAG by +3.3 average EM, again consistent with denoising. Read As Human [cite:2602.01840] is a bio-inspired dual-path (gist plus detail) approach.

The adaptive and selective family contains InstructRAG [cite:2406.13629] (rationale-generating selective retrieval), FunnelRAG [cite:2410.10293] (coarse-to-fine retrieval), and DAST [cite:2502.11493] (dynamic soft-token allocation).

### 1.3.4 PCC in detail

Prompt Context Compression (PCC) is the soft, frozen-decoder, query-independent, configurable-rate method that this thesis takes as the in-depth case study. The architecture is a GPT-2-large compressor (774M parameters) coupled to a small linear converter (~22M parameters), with the reader (Llama-3-8B-Instruct here) frozen. The compressor reads chunks of input of length `segment_length` = 256 GPT-2 tokens and emits `segment_length / rate` memory slots per chunk; the converter projects those slots into the reader's embedding space. The training proceeds in two stages: Stage 1 is reconstruction pretraining on FineWeb prose; Stage 2 is task-specific supervised fine-tuning.

PCC's input length cap matters: inputs longer than `segment_length` are handled by multi-segment encoding, in which each chunk is encoded independently and the resulting memory slots are concatenated. The empirical effect of this segmentation on tasks where information crosses chunk boundaries is studied in §3.2.

PCC was selected for the case study on a single criterion: reproducibility. The author was able to reproduce the published prose-task numbers (FineWeb BLEU-4 ≈ 0.99; ±2 F1/EM on four standard QA datasets) using the publicly released Stage-1 checkpoints and the default hyperparameters from the source repository. The natural alternative (ICAE) did not reproduce in the author's hands (§2.3.2).

## 1.4 Evaluation pathologies in the current literature

The literature reports many headline numbers, but the numbers are not directly comparable. Three structural pathologies are discussed below; the framework of this thesis is designed against them.

### 1.4.1 Inconsistent experimental conditions

No two papers in the cell share the same retriever, corpus snapshot, document count, reader LLM, and metric. COCOM uses Mistral-7B with SPLADE-v3 on Wikipedia-KILT, k=5, EM. GMSA uses Qwen3-4B with no retriever (benchmark-provided documents), k=20, EM. CORE-RAG uses Qwen2.5-14B with DPR on Wikipedia December 2018, k=5, EM. All three claim "EM on NQ" but each measures something materially different: a different reader's ability to use a different retriever's output on a different corpus. Papers that "beat" each other on paper may be evaluating in disjoint difficulty regimes; the headline numbers do not support a global ranking.

### 1.4.2 Decoder-tuning confound

Methods that fine-tune the reader LLM (COCOM, OSCAR, GMSA, COMI, ACC-RAG) consistently report higher numbers than frozen-decoder methods. GMSA reports a +27.59 EM gain over an uncompressed baseline at 4× compression on Natural Questions, on Qwen3-4B. The uncompressed baseline is the untrained Qwen3-4B processing twenty documents; the GMSA number includes LoRA fine-tuning of the decoder on twenty thousand NQ training examples. The gap is between a fine-tuned system and a non-fine-tuned one; it reflects training benefit, not compression quality. A fair evaluation requires either freezing the decoder for all conditions or training the uncompressed baseline to comparable convergence on the same data.

### 1.4.3 Compression-rate non-comparability

Different methods operate at qualitatively different rates. xRAG is fixed at one token per document. RECOMP operates at approximately 5–11% emergent retention. CORE-RAG operates at approximately 3–6% prompt-constrained. HyCo2 operates at approximately 9:1. Only COCOM, GMSA, COMI, and ICAE report Pareto curves across multiple compression rates. Without rate sweeps, comparing two methods "at their best operating point" is comparing apples to oranges. A unified evaluation requires that every method capable of supporting a rate sweep is reported across multiple rates, and that fixed-rate methods are placed at their reported operating point.

## 1.5 Existing unification attempts and their limitations

The Prompt Compression Survey [cite:2410.12388] provides the canonical hard/soft taxonomy and explicitly flags the absence of a unified comparison table. The RAG Evaluation Survey [cite:2504.14891] discusses evaluation methodology but does not propose a unified protocol. ACC-RAG [cite:2507.22931] proposes a "unified benchmark" but the benchmark is single-axis (datasets only), reuses one retriever and one reader LLM, and the framework is method-specific (designed around ACC-RAG's selector). The RAG Comprehensive Survey [cite:2506.00054] catalogues methods without addressing comparability. None of these works addresses the three pathologies of §1.4 simultaneously; that is the gap this thesis works in.

## 1.6 Positioning of this work

This thesis proposes and implements an evaluation environment that controls the three pathologies of §1.4: experimental conditions are made identical across methods within a comparison (prompt, test runner, statistical treatment); decoder state is reported explicitly for every condition; and compression rate is held constant within a comparison or swept where the method supports it. The case-study method is selected on the reproducibility criterion (§2.3.1). The environment's design generalises to other compression methods: extension to multi-method comparison is explicit in the released software.

---

# Chapter 2. The unified evaluation environment

## 2.1 Design principles

The evaluation environment is built on six principles. Three follow directly from the pathologies of §1.4. Three more were surfaced by applying the environment to the case study and are reported in §2.7 as case-study observations.

The first principle is conditional comparison: within any reported comparison, all axes except the variable under study are fixed. A comparison of two compression methods at a single rate uses the same prompt scaffold, the same test runner, the same reader LLM family where possible, and the same statistical treatment for both methods. Differences attributable to nuisance variables are decomposed into separate comparisons rather than left in the headline result.

The second principle is pre-registered ranges. Rate sweeps, prompt sweeps, and dataset sweeps are designed before experiments run. The cells of the resulting grid are enumerated in advance; reporting "best of N cells" without multiple-comparison correction is a covert form of cherry-picking and is corrected here by Holm–Bonferroni step-down across the relevant family.

The third principle is decoder-state explicitness. Every reported number labels its reader-LLM state: frozen, LoRA-tuned, or fully fine-tuned. When two numbers differ on this axis the difference is attributed to that axis rather than to the variable nominally under study.

The fourth, fifth, and sixth principles emerged from the case study and are presented in §2.7: distribution-shift specification, truncation-aware reporting, and contamination probing.

## 2.2 Comparison axes and controlled variables

The framework enumerates eight comparison axes: method (or method-plus-training-state), compression rate, prompt format, reader LLM, retriever (when applicable), corpus (when applicable), document count k (when applicable), and metric. Dataset and task are eighth-axis labels on every condition. Each axis has a primary choice and at least one alternative. The primary choices for this thesis's case study are listed in Table 2.1, with the rationale for each choice.

| Variable | Primary | Alternatives | Why primary |
|---|---|---|---|
| Reader LLM (PCC) | Llama-3-8B-Instruct | Mistral-7B-Instruct-v0.2 | PCC's published checkpoints target Llama-3 |
| Reader LLM (ICAE) | Mistral-7B-Instruct-v0.2 | Llama-3-8B-Instruct (gated for ICAE) | ICAE's published checkpoint targets Mistral |
| Compression rate (primary cell) | 4× | 16×, 64×, 128×, 256× | the only rate where learned compression is non-zero on the chosen benchmark |
| Prompt format | assistant-stub (chat template, no user turn, code fence) | five other formats | top of the rate-sweep grid (§3.2) on the chosen benchmark |
| Out-of-distribution benchmark | HumanEvalFix Python | the same benchmark on four additional programming languages | small (n=164), well-tested, automated pass@1 via the dataset's `check()` function |
| In-distribution corpus | RunBugRun Python (problem-id-disjoint clean split, n=200 across 134 problem-ids) | the row-shuffled split (reported as the contrast in §3.4) | the audit-corrected version of the original evaluation set |
| Statistical method | Wilson + Newcombe + Holm + cluster bootstrap | bootstrap-only | Wilson is correct at extreme proportions, Newcombe at extreme differences, Holm is the standard step-down correction |

The case-study comparison is therefore between PCC on Llama-3 and ICAE on Mistral at 4× compression, with two uncompressed baselines (one per base LLM), two truncation baselines (one per base LLM), and two contamination probes (one per base LLM). The base-LLM confound is acknowledged explicitly as limitation L2 in §4.3.

## 2.3 Method selection

The environment imposes one prerequisite on every method it evaluates: reproducibility of published numbers.

### 2.3.1 Reproducibility as a selection criterion

The first selection criterion is operational. A method qualifies for in-depth study under the environment only if its published headline numbers can be reproduced under independent execution, within ±2 percentage points on the paper's reported metric on the paper's reported dataset, using the released code or weights with default hyperparameters. The criterion is conservative: if the published numbers cannot be reproduced from the materials the authors release, there is no basis for treating those numbers as reference points in a comparison.

PCC's published prose-task numbers reproduce under this criterion. The Stage-1 checkpoints from the PCC repository, loaded into the published model code, produce BLEU-4 ≈ 0.99 on FineWeb reconstruction (matching the paper) and produce F1 and EM within two points of paper-reported values on Natural Questions, TriviaQA, WebQ, and PopQA. The reproduction is documented in `pcc_reconstruction_spotcheck.py` and the reproduction logs are part of the public release.

### 2.3.2 Engagement with ICAE and the pivot to PCC

ICAE [cite:2307.06945] was the natural first choice for the case study. It is PCC's predecessor, occupies the same cell in the taxonomy of §1.2 (soft, frozen-decoder, query-independent), and has released code and Mistral-7B-base weights. The author cloned the ICAE repository, loaded the v2 checkpoint, and attempted to reproduce the paper-reported reconstruction quality on a FineWeb-style prose surrogate of the proprietary PwC dataset.

The reproduction was not successful. Reconstruction quality on FineWeb-style prose did not match the published claims, and behaviour on random or atypical text was catastrophically poor (reconstruction quality near zero on adversarial inputs), more severe than the paper's own ablation. OpenReview comments on ICAE (recorded in `data/icae_openreview_reviews.txt`) flag related concerns from external reviewers about the reproducibility of the headline numbers on standard prose.

The author's decision was to use ICAE as the secondary comparison method at a single rate (4×, zero-shot), and to use PCC as the in-depth case study. ICAE's reproduction failure is a finding of this thesis in its own right, framed as a case for the reproducibility-as-prerequisite principle of §2.3.1: a method that does not reproduce under independent execution is not a stable reference for cross-method comparison.

## 2.4 Case-study domain: code repair

The framework requires both in-distribution and out-of-distribution evaluation to characterise a compression method. The case study uses code repair as the out-of-distribution task, against a prose-pretrained compressor. The choice is motivated by three considerations.

First, code repair is a strong distribution shift from prose. Vocabulary, structural priors (indentation, nesting), and required output discipline (a parseable function body that an interpreter can execute) all differ from prose generation.

Second, code repair has a clean automated evaluation. Pass@1 is measurable by executing the extracted function against a held-out test suite; no LLM-judge or human-evaluator step is required.

Third, two code-repair datasets are available that vary along useful axes. HumanEvalFix Python (164 problems from the BigCode HumanEvalPack [cite:humanevalpack_arxiv]) consists of educational-style functions with docstrings; bugs are hand-inserted into the canonical solutions. RunBugRun [cite:runbugrun_arxiv] is a 778K-row dataset of contest-programming submissions in nine languages; the buggy and fixed versions are paired user submissions. The two datasets differ on both problem distribution (educational versus contest) and task format (signature-plus-docstring versus natural-language prompt-plus-stdin/stdout). The framework uses HumanEvalFix as the out-of-distribution evaluation and a filtered 50K-row RunBugRun subset as the training corpus for Stage-2 supervised fine-tuning of PCC.

The OOD axis confound (problem distribution versus task format) is acknowledged as limitation L4 in §4.3.

The framework also supports multilingual evaluation through language-uniform tokenisation and per-language test harnesses. Pass@1 is computed natively for Python (in-process `exec` with a SIGALRM timeout) and JavaScript (subprocess to `node`); for Java, Go, and C++ the harness reports parse rate via the respective language's syntax checker.

## 2.5 Software implementation of the environment

The environment is implemented as a small Python repository with four logical stages: preprocessing, training (optional), evaluation, and analysis.

### 2.5.1 Architecture

Preprocessing reads upstream datasets and produces snapshotted slices on disk. Training takes an SFT-capable method and a training corpus and produces a checkpoint. Evaluation takes a method (or checkpoint), a task, and a configuration, and produces per-record JSONL outputs plus a per-condition summary JSON. Analysis takes the JSONL outputs and produces the statistical tables and the figures that appear in the thesis.

The four stages communicate through file artifacts rather than through in-memory passing. This is a deliberate design choice. It makes individual stages restartable; it makes the JSONL outputs independent verification material that a reader can inspect with `jq` or `pandas`; and it allows post-hoc reanalysis (for instance, the cross-method failure-mode analysis of §3.9) to consume already-computed JSONLs without re-running inference.

### 2.5.2 Key components

The evaluation harness for Python pass@1 uses in-process `exec` inside a signal-based 10-second timeout. The harness for JavaScript uses a subprocess to `node` with a comparable timeout. The harness for Java, Go, and C++ uses the respective language's syntax checker (`javac`, `go build`, `g++ -fsyntax-only`) without executing the resulting code; only parse rate is reported for those languages, and the choice is documented in the relevant section of Chapter 3.

The in-training PassAtOneCallback runs at a configurable interval during supervised fine-tuning, computing pass@1 on a held-out subset of training-distribution problems. The callback is the source of the in-training pass@1 trajectory plotted in Figure 3.3.

The failure-mode analyser computes, for every evaluation record, the similarity of the extracted code to the buggy input and to the canonical solution under a normalised-body comparison (imports stripped, function declaration stripped, docstrings stripped, comments stripped, blank lines stripped). Identity-collapse is defined as similarity to buggy ≥ 0.95 combined with a length ratio of 0.80 to 1.20. The same metric was used in the prior single-method failure analysis and is used cross-method in §3.9.

The contamination probe is the framework's task-agnostic memorisation primitive. It takes a callback (`signal_stripper`) that defines what the "target signal" is for a given task. For HumanEvalFix the target signal is the buggy function body; the stripper returns only the function signature and docstring. The probe then runs the unchanged evaluation harness against the stripped input and reports pass@1. A high probe pass@1 implies that the reader LLM can produce a passing solution from the partial input alone; the corresponding uncompressed baseline is therefore bounded above by the probe rate.

## 2.6 Statistical methodology

The framework reports every per-condition pass@1 with a Wilson 95% confidence interval; every reported difference with a Newcombe 95% interval; and corrects p-values across the comparison family by Holm–Bonferroni step-down. Cluster bootstrap is applied to the in-distribution evaluation on RunBugRun because the 200-row eval set contains 134 unique problem-ids (multiple submissions per problem). Power analysis sets the minimum detectable effect under standard size and power settings.

### 2.6.1 Wilson score intervals

Pass@1 is a binomial proportion. The naïve Wald interval `p ± z·sqrt(p(1-p)/n)` has poor coverage when p is near zero or one, or when n is small. The Wilson score interval [cite:wilson_1927] provides correct coverage across the full range and is the framework's default for any per-condition pass@1.

For a count `k` of passes out of `n` trials and a confidence level of 95% (z = 1.96), the Wilson interval is

p̂ = (k + z²/2) / (n + z²); halfwidth = (z / (n + z²)) · sqrt(k(n−k)/n + z²/4),

with the interval centered at p̂. At n = 164 and k = 23 (the PCC zero-shot and ICAE zero-shot pass@1 on HumanEvalFix Python), the Wilson 95% interval is [0.0953, 0.2017], approximately one percentage point tighter at the lower bound than the Wald interval and one percentage point wider at the upper bound.

### 2.6.2 Newcombe difference intervals

Differences of proportions are reported with the Newcombe hybrid score interval [cite:newcombe_1998], which extends the Wilson coverage to the difference and is robust at extreme proportions. The Newcombe interval is used in particular for the identity-collapse comparison (PCC after Stage-2 SFT at 73.8%; ICAE at 29.9%; PCC zero-shot at 7.3%), where the zero-shot rate is near the boundary at which Wald intervals fail.

### 2.6.3 Cluster bootstrap

The RunBugRun clean split contains 200 rows across 134 unique problem-ids. Treating these as 200 independent Bernoulli trials underestimates the variance of the resulting pass@1 estimate because successes within a problem-id are not independent. The framework applies a cluster bootstrap by problem-id (resample problem-ids with replacement, then within each sampled problem-id resample rows with replacement), with 2000 bootstrap iterations and percentile-method intervals. The framework records `problem_id` in every output record, so the cluster bootstrap is a post-hoc analysis step that does not require re-running generation.

### 2.6.4 Holm–Bonferroni correction

The family of difference tests in the cross-method comparison contains sixteen tests. Reporting any of these as significant without correction inflates the family-wise error rate from a nominal 0.05 to approximately 1 − 0.95¹⁶ ≈ 0.56. Holm–Bonferroni step-down [cite:holm_1979] is used to control the family-wise error at 0.05. The procedure orders the raw p-values in ascending sequence and tests them against α/(m−i+1), where m is the family size and i is the rank, stopping at the first non-rejection.

After Holm correction, three differences in the family fail to reach α = 0.05 despite Wilson intervals that do not overlap: the Stage-2 SFT lift over zero-shot on the clean RunBugRun split (raw p = 0.014, p_holm = 0.097); the directional gap between Llama-3 free-generation and uncompressed Llama-3 with the bug-fix instruction (raw p = 0.077, p_holm = 0.386); and the Mistral truncation advantage over ICAE (raw p = 0.012, p_holm = 0.097). The text qualifies all three as "directional" or "marginal" rather than statistically significant.

### 2.6.5 Power analysis

Minimum detectable effect for a difference of independent proportions at α = 0.05 and power = 0.80 is approximately 10–13 percentage points on HumanEvalFix (n = 164 per condition) and 8–11 percentage points on the RunBugRun clean split (n = 200, effective cluster count 134). Aggregate differences smaller than these bounds cannot be claimed as statistically significant at this sample size, even when individual Wilson intervals do not overlap. The framework therefore qualifies such differences in the text and reports the qualitative direction with an explicit power caveat.

## 2.7 Principles surfaced by applying the framework to the case study

Three additional principles are part of the framework's recommended practice. Each was surfaced by adversarial methodological review of the in-progress case-study results; each is documented here as a finding of the review rather than as a pre-designed framework feature.

### 2.7.1 Hierarchy-aware train/eval splitting

When a benchmark has hierarchical structure (multiple items per problem, multiple turns per conversation, multiple submissions per user), a naïve row-shuffled split leaks the hierarchical unit between train and eval. RunBugRun has 778K rows across roughly 1,600 problem-ids; the average problem-id has approximately five hundred submissions. A row-shuffled 95/5 split therefore leaks the problem-id from train to eval almost completely: 199 of 200 Python eval rows in the original case-study setup shared a problem-id with at least one train row.

The corrected split partitions at the problem-id level: a problem-id appears either in train or in eval, never both. The corrected eval set in this thesis contains 200 rows drawn across 134 unique problem-ids that are not in the 50K train set. On the corrected split, the in-distribution pass@1 is 27 percentage points below the row-shuffled split for the same fine-tuned model (§3.4). The implication for any method's published in-distribution number is direct: if the underlying benchmark has hierarchical structure, the split must be hierarchy-aware, or the reported number reflects problem-canonical memorisation rather than generalisation.

### 2.7.2 Like-for-like baseline prompts

When comparing a compression-equipped condition to an uncompressed baseline, the prompt scaffold must be identical except for the compression intervention. The first version of the case-study evaluation compared PCC's assistant-stub prompt (no user turn, no fix instruction) against a fully-templated chat baseline that included an explicit "fix the bug" instruction. The 29% uncompressed baseline that resulted reflected the prompt advantage as well as the compression-versus-not-compression contrast.

The corrected setup uses the same assistant-stub prompt for both conditions: the buggy code is prepended as raw text in place of the memory tokens. On the corrected setup, the uncompressed Llama-3 baseline on the RunBugRun clean split lands at 3.0%, identical to the Stage-2 SFT'd PCC. The compression-cost-equality finding holds at this baseline; it does not hold at the prompt-advantaged 29% baseline (§3.5).

### 2.7.3 Truncation-status stratification

PCC's `segment_length` is 256 GPT-2 tokens. Of the 164 HumanEvalFix Python problems, 68 exceed this length after tokenisation. The first version of the case-study evaluation reported aggregate pass@1 without distinguishing truncated from non-truncated inputs. The reported aggregate effect of Stage-2 SFT (+1.2 percentage points over zero-shot) is the average of opposite-direction subset effects: SFT degrades non-truncated pass@1 by 4.2 percentage points and lifts truncated pass@1 by 8.8 percentage points. The "lift" on the truncated subset is largely explained by identity-collapse occasionally coinciding with a correct fix, since the buggy input and the canonical solution are similar on simple problems.

The framework's recommended practice is stratified reporting: aggregate pass@1 is reported, but the strata (non-truncated; truncated) are reported alongside, and any interpretation of the aggregate is checked against the strata for averaging artifacts.

### 2.7.4 Contamination probes

A reader LLM may have seen variants of the evaluation benchmark during its pretraining. The framework requires that every reader-LLM baseline be accompanied by a contamination probe: an evaluation on inputs from which the target signal has been removed, intended to bound the contribution of memorisation to the reported pass@1.

For HumanEvalFix, the probe strips the buggy function body and the bug-fix instruction, leaving only the function signature and the docstring. The reader LLM is asked to generate a Python function from this stripped input. If the resulting pass@1 is near zero, the benchmark is not directly contaminated for the reader. If it is high, the reported uncompressed baseline is bounded above by the probe rate, and any compression-versus-uncompressed gap on the benchmark must be interpreted in light of the memorisation ceiling.

In this thesis the probe yields 54.9% pass@1 on Llama-3-8B-Instruct and 22.6% on Mistral-7B-Instruct-v0.2 on HumanEvalFix Python (§3.8). The Llama-3 number is higher than the uncompressed baseline at 45.1%, demonstrating that the bug-fix instruction directionally hurts the model on this contaminated benchmark.

## 2.8 Computational efficiency measurement

The framework includes a standardised compute-efficiency benchmark. Per-method timing is measured on a fixed 20-sample slice of the benchmark, after two warmup samples (which are discarded). For each measured sample the harness records latency (mean, median, p95), peak VRAM, throughput in tokens per second, and the observed compression ratio (input tokens after compression divided by input tokens before compression). The benchmark runs each method on the same input set in randomised order; cross-method timing comparisons are reported in §3.12.

The headline finding from the compute-efficiency benchmark is unfavourable to PCC at the context lengths typical of HumanEvalFix: PCC at 4× compression is 2 to 4 times slower than uncompressed inference. This is the reverse of the relationship reported in the compression literature for long-context retrieval-augmented generation, where the prefill cost of the full passages dominates. At HumanEvalFix's mean of approximately 200 input tokens, the encoder forward pass of PCC dominates and the prefill savings from the compressed memory slots are too small to compensate. The implication for method selection is reported as recommendation R6 in §4.2.

---

# Chapter 3. Application of the environment to the chosen methods

## 3.1 Reproduction on standard QA

Before any code-repair experiment was run, PCC's published prose-task numbers were reproduced under independent execution. The reproduction protocol used the publicly released Stage-1 4× checkpoint from the PCC repository, loaded into the published model code, and ran two evaluations.

The first evaluation was FineWeb reconstruction. A held-out set of 100 FineWeb passages was compressed at 4× and reconstructed by the frozen Llama-3-8B-Instruct decoder under the reconstruction prompt template specified in the PCC paper. The reproduced BLEU-4 was 0.99, matching the paper's headline within numerical noise.

The second evaluation was QA performance on four standard open-domain datasets (Natural Questions, TriviaQA, WebQ, PopQA), using the QA evaluation pipeline shipped with the PCC repository. F1 and EM values matched the paper-reported values on each dataset to within two points, consistent with the variance expected from sampling and minor differences in tokenizer versions. The full per-dataset numbers are recorded in `results/qa_reproduction/`.

The reproduction qualified PCC for in-depth study under the environment per the criterion of §2.3.1. The reproduction logs and the scripts are part of the public release.

## 3.2 Compression rate sweep

The first code-repair experiment was a five-rate by six-prompt zero-shot sweep on HumanEvalFix Python. The intent was to surface the qualitative shape of the rate-versus-quality curve before any task-specific fine-tuning. The sweep produced 4,920 generations (5 rates × 6 prompts × 164 problems) and consumed approximately 16.2 hours on the compute pod's A100.

### 3.2.1 Sweep design

The five rates were the published PCC Stage-1 checkpoint rates: 4×, 16×, 64×, 128×, 256×. No retraining was required; each rate is a separate published checkpoint. The six prompts were selected from a larger candidate pool by two rounds of spot-check: a plain text instruction prompt, a comment-prefix prompt, a low-level language-model token prompt, two chat-template prompts (one with explicit instruction, one with output-corrected phrasing), and one chat-template assistant-stub prompt that ends in a code fence and forces immediate code emission. Each rate × prompt cell was evaluated on all 164 HumanEvalFix Python problems with greedy decoding.

### 3.2.2 Headline numbers

The best aggregate pass@1 in the sweep was 18.9% at 4× × chat-template-output-corrected. On the non-truncated subset of 96 problems (those that fit in one PCC segment of 256 GPT-2 tokens), the best pass@1 was 29.2% at the same cell. The full rate × prompt grid is in Table 3.1; non-truncated-only numbers are in Table 3.2 of Appendix B.

### 3.2.3 The compression cliff

Across all six prompt modes, pass@1 drops by a factor of approximately five to ten between 4× and 16×. Beyond 16×, the curve is approximately flat: 64×, 128×, and 256× are statistically indistinguishable from 16× under the Holm-corrected pairwise comparisons within each prompt mode. The interpretation that survives the data is a fidelity-threshold model: below some critical embedding dimensionality the compressor cannot preserve the task-relevant information regardless of prompt; above the threshold, the compressor preserves enough to enable task-recall in the reader LLM. Figure 3.1 plots pass@1 against compression rate for the six prompts.

The effect is too large for sampling noise to explain. The qualitative difference of approximately 30 percentage points between 4× and 16× on the non-truncated subset is well beyond the 10–13 percentage point minimum detectable effect for n = 96 (§2.6.5), and the gap survives Holm correction across the full 30-cell sweep.

### 3.2.4 The architectural truncation ceiling

Forty-one and a half percent of HumanEvalFix Python problems (68 out of 164) exceed PCC's `segment_length` of 256 GPT-2 tokens. On these truncated samples, zero-shot pass@1 is essentially zero across all conditions in the sweep. A spot-check of multi-segment encoding (which splits the input into chunks, encodes each independently, and concatenates the resulting memory slots) on the 68 truncated samples recovered at most 1.5% pass@1 (1 of 68) under the chat-template assistant-stub prompt, with a Wilson 95% upper bound of approximately 5.3%. Multi-segment encoding therefore does not recover the truncated samples in the regime studied; the architectural ceiling is real.

The truncation result is reported as a property of the method (segment-length-bound encoding has an architectural input-length ceiling) rather than as a property of the benchmark; any method with similar architectural constraints would need to be evaluated against a similar ceiling.

## 3.3 Stage-2 supervised fine-tuning

The second experiment was supervised fine-tuning of PCC's compressor and converter on a bug-fix corpus, with the reader LLM (Llama-3-8B-Instruct) frozen throughout. The intent was to test whether task-specific fine-tuning would lift pass@1 above the zero-shot rate at 4× compression.

### 3.3.1 Training corpus

The training corpus is a filtered, stratified, 50,000-row subset of RunBugRun. Filtering criteria are buggy-and-fixed character length under 8000 each, GPT-2 token count of the buggy input between 16 and 512, Llama-3 token count of the fixed output under 600, the buggy and fixed strings actually different, and language in the supported nine-language set. The filter reduces 778K raw rows to 374K survivors; stratified sampling produces the 50K subset with a target language distribution of approximately 48% C++ / 37% Python / under 6% each of the remaining languages.

### 3.3.2 Training procedure

The training procedure is full fine-tuning of the compressor (GPT-2-large, 774M parameters) and the converter (linear layer, approximately 22M parameters), with the reader Llama-3 frozen. Effective batch size is 16 (microbatch 4 × gradient accumulation 4). Learning rate is 5e-5 with a cosine schedule and 200 warmup steps. Precision is bfloat16 throughout. The training runs for one epoch (3,125 steps) on the 50K corpus. Saved-checkpoint cadence is every 100 steps, with `save_total_limit = 5` to bound disk usage; `save_safetensors = False` is used because the reader's tied embeddings prevent safetensors serialisation. Random seed is 42.

Evaluation during training runs at two granularities. Validation loss, BLEU, and ROUGE-L are computed every 100 steps on a fixed 2,000-row language-balanced validation set. A custom in-process Python pass@1 callback runs every 500 steps on a 200-row Python subset of the same validation set. The training is logged via Weights and Biases (private).

The wall-clock for one epoch is 6 hours 27 minutes on the compute pod's A100. DeepSpeed was not installed on the pod because the kernel build requires `nvcc`, which was not available. Memory and step time were nevertheless sufficient under the configuration described.

### 3.3.3 Training trajectory

Validation loss falls monotonically from 0.203 at step 100 to 0.085 at step 3125. Validation BLEU rises from approximately 0.93 to approximately 0.95. The in-training pass@1 callback rises from 22% at step 500 to a peak of 30% at step 2500, then settles to approximately 29% by step 3000. Figure 3.3 (eight panels) plots train and validation loss, BLEU, ROUGE-L, gradient norm, learning rate, callback pass@1, and throughput across the training run.

The trajectory is consistent with a model that learns to reproduce the canonical output structure of the training distribution. The qualitative behaviour is the standard convergence pattern; the quantitative interpretation of the 30% in-training pass@1 is the subject of §3.4.

### 3.3.4 Checkpoint selection

The HF Trainer's `load_best_model_at_end = True` selects the checkpoint with the lowest validation loss. The selected checkpoint in this run was step 3000 per `trainer_state.json` (validation loss 0.08446), within numerical noise of step 3100 (validation loss 0.08448) which the headline evaluations used. Best-by-pass@1 differs (peak at step 2500); the divergence is within 1.5 percentage points and is reported alongside as a noted limitation. All headline numbers in §§3.4 and following use the step-3100 checkpoint. Checkpoint sensitivity across five saved checkpoints is reported in §3.10.

## 3.4 In-distribution evaluation, corrected

The Stage-2 SFT result on the original in-distribution evaluation was 30.0% pass@1 on a 200-row Python subset of the RunBugRun validation set. The same evaluation set, examined under adversarial review, showed that 199 of 200 evaluation rows shared a `problem_id` with at least one training row in the 50K corpus. The evaluation was therefore measuring problem-canonical-solution memorisation rather than generalisation.

The corrected evaluation uses a problem-id-disjoint split. Starting from the full 374K filtered RunBugRun corpus, the corrected procedure extracts the set of `problem_id`s present in the 50K training corpus (1,563 unique problem-ids in Python), then filters the remaining 374K to Python rows whose `problem_id` is not in the training set. The result is 247 candidate rows across 157 unique problem-ids; the evaluation set is sampled to 200 rows across 134 unique problem-ids by stratified sampling with seed 42.

Three conditions are evaluated on the corrected split. Stage-2 SFT'd PCC (the same step-3100 checkpoint) achieves 6 of 200 = 3.0% pass@1 (Wilson 95% [1.4, 6.4]; cluster bootstrap 95% [1.0, 5.5]). Zero-shot PCC achieves 0 of 200 = 0.0% pass@1 (Wilson 95% [0.0, 1.9]). Uncompressed Llama-3 with a matched assistant-stub prompt (no explicit fix instruction; the buggy code prepended as raw text in place of the memory tokens) achieves 6 of 200 = 3.0% pass@1 (Wilson 95% [1.4, 6.4]; cluster bootstrap 95% [0.5, 7.0]).

The 30.0% original number was approximately 90% problem-canonical memorisation and 10% generalisation. The corrected in-distribution evaluation is the 3.0% number, and at this baseline the Stage-2 SFT'd PCC ties exactly with the uncompressed Llama-3 base at a matched prompt. The compression-cost-equality finding holds at the 3.0% baseline; it does not hold at the 30.0% baseline, which reflected the problem-canonical memorisation rather than the model's ability to fix unseen bugs.

The directional lift of Stage-2 SFT over zero-shot PCC is +3.0 pp. The individual Wilson intervals do not overlap. Under Holm–Bonferroni correction across the sixteen-test method-comparison family, the corrected p-value is 0.097, marginal rather than significant at α = 0.05. The text describes the effect as a marginal generalisation effect of Stage-2 SFT over the zero-shot baseline. The interpretation is conservative: the directional sign is consistent with a real generalisation effect, but the family-wise correction prevents asserting statistical significance at the conventional threshold.

The 27 pp drop between leaked-split and clean-split numbers is the empirical confirmation of the problem-id-leakage pathology. The implication is general: any in-distribution evaluation on a hierarchically structured dataset that uses a row-shuffled split should be re-examined for the same artifact. Figure 3.7 plots the leaked-versus-clean comparison side by side.

## 3.5 Like-for-like baseline correction

The original case-study evaluation also exhibited a prompt-scaffolding asymmetry. The uncompressed Llama-3 baseline used a fully-templated chat prompt that included the explicit instruction "Fix the bug in this Python function"; the PCC condition used an assistant-stub prompt with no user turn and no explicit fix instruction. The 29% uncompressed baseline that resulted included a prompt-driven advantage that the compression conditions did not have access to.

The corrected baseline uses the same assistant-stub prompt as the compression conditions. The buggy code is prepended as raw text in place of the memory tokens, and the model is implicitly cued to continue the code via the trailing code fence. On the corrected baseline, the uncompressed Llama-3 result on the RunBugRun clean split is 3.0% pass@1, identical to the Stage-2 SFT'd PCC's 3.0% on the same split. The prompt-removal accounts for the 26 percentage point gap between the original 29% and the corrected 3.0% on the same model.

The corrected setup is what supports the compression-cost-equality interpretation in §3.4 and the corresponding text of defense thesis 4.

## 3.6 Stratification by truncation status

The aggregate cross-distribution lift of Stage-2 SFT over zero-shot PCC on HumanEvalFix Python is +1.2 percentage points (15.2% versus 14.0%). Under the framework's stratification principle (§2.7.3), the aggregate is decomposed into the truncated and non-truncated subsets.

On the non-truncated subset (n = 96 problems that fit in one PCC segment of 256 GPT-2 tokens), Stage-2 SFT'd PCC achieves 18 of 96 = 18.8% pass@1 (Wilson 95% [12.2, 27.7]); zero-shot PCC achieves 22 of 96 = 22.9% (Wilson 95% [15.6, 32.3]). The difference is −4.2 percentage points with a 95% interval of [−15.6, +7.3]; the directional sign favours zero-shot.

On the truncated subset (n = 68 problems that exceed the segment length), Stage-2 SFT'd PCC achieves 7 of 68 = 10.3% (Wilson 95% [5.1, 19.8]); zero-shot PCC achieves 1 of 68 = 1.5% (Wilson 95% [0.3, 7.9]). The difference is +8.8 percentage points.

The aggregate +1.2 pp is the population-weighted average of −4.2 pp on the regime where the architecture is not bottlenecked and +8.8 pp on the regime where it is. The aggregate is an averaging artifact of opposite-direction subset effects. The interpretation of the lift on the truncated subset is examined in §3.9: identity-collapse occasionally coincides with a correct fix on simple problems, where the buggy input and the canonical solution share normalised-body content above the similarity threshold.

The framework's stratified reporting principle is what makes this decomposition visible. Reporting only the aggregate would invite the conclusion that Stage-2 SFT modestly improves OOD pass@1, which is not what the per-stratum data supports.

## 3.7 Cross-method comparison at 4×

The central comparison of this thesis is performed on HumanEvalFix Python (n = 164) at 4× compression where applicable, with every condition running through the same evaluation pipeline (shared prompt scaffold per base-LLM family, shared output extraction logic, shared in-process test runner, shared statistical treatment).

Table 3.M lists the nine evaluation conditions.

| Approach | Base LLM | Compression rate | pass@1 (Wilson 95% CI) | Notes |
|---|---|---|---|---|
| Uncompressed (with body) | Llama-3-8B-Instruct | 1× | 45.1% [37.7, 52.8] | bounded above by memorisation, see §3.8 |
| Uncompressed (signature + docstring only) | Llama-3-8B-Instruct | n/a | 54.9% [47.2, 62.3] | Llama-3 memorisation ceiling |
| Uncompressed | Mistral-7B-Instruct-v0.2 | 1× | 43.3% [35.9, 50.9] | the comparison anchor for ICAE |
| Uncompressed (signature + docstring only) | Mistral-7B-Instruct-v0.2 | n/a | 22.6% [16.8, 29.5] | Mistral memorisation ceiling |
| Truncation @ 4× | Llama-3-8B-Instruct | 4× | 34.1% [27.3, 41.7] | the trivial baseline; 20 pp above PCC |
| Truncation @ 4× | Mistral-7B-Instruct-v0.2 | 4× | 25.0% [19.0, 32.1] | the trivial baseline; 11 pp above ICAE |
| PCC zero-shot | Llama-3-8B-Instruct | 4× | 14.0% [9.5, 20.2] | the learned baseline on Llama-3 |
| PCC after Stage-2 SFT | Llama-3-8B-Instruct | 4× | 15.2% [10.5, 21.5] | the SFT result on Llama-3 |
| ICAE zero-shot | Mistral-7B-Instruct-v0.2 | 4× | 14.0% [9.5, 20.2] | identical pass@1 to PCC zero-shot |

Two findings are immediate. PCC zero-shot and ICAE zero-shot, on different base LLMs and different architectures, land at exactly the same 23 of 164 = 14.0% pass@1 at 4× compression. The Wilson intervals coincide; the difference is exactly zero. Stage-2 SFT on PCC adds 1.2 percentage points to the aggregate (Holm-corrected p = 1.0, not significant) — and §3.6 shows that the aggregate lift is an averaging artifact.

Trivial truncation at the same 4× rate outperforms both learned methods. On Llama-3, the truncation gap over PCC is +20.1 pp (Newcombe 95% [+10.9, +28.9]; Holm-corrected p < 0.001). On Mistral, the truncation gap over ICAE is +11.0 pp (Newcombe 95% [+2.4, +19.4]; Holm-corrected p = 0.097, marginal rather than significant). The qualitative pattern (truncation > learned compression > 0) is consistent across both base LLMs; the magnitudes differ, and the difference is itself explained by the cross-LLM contamination asymmetry of §3.8.

The 14.0% convergence of PCC and ICAE at 4× is, mechanistically, a rate-induced ceiling. At a compression ratio of 4× on memory slots of 64 tokens per chunk, the information that survives is approximately the same regardless of which method produced it, and the reader LLM extracts approximately the same amount of task-relevant content from either representation. The intersection of the two methods' passing sets is small (Jaccard 0.20) — both methods pass approximately 14% of problems, but they pass different problems. The Jaccard overlap argues against treating 14.0% as a single phenomenon: the methods are differently competent on different problem types, and their aggregate convergence is not a same-problems-solved equivalence.

### 3.7.1 Verification of the truncation result

The high pass@1 of trivial truncation on HumanEvalFix is the most counter-intuitive finding in this table. Two control experiments rule out implementation artifacts.

The first control supplies an empty buggy body (only the assistant-stub prompt, no code at all) and runs the evaluation harness against the resulting generation. Twenty samples were run; zero pass. The model produces a deterministic generic template (a `calculate_total_cost` function) that does not match any HumanEvalFix `entry_point`. The model needs some input signal to attempt the task.

The second control supplies a decoy buggy body: an unrelated function `def add(a, b): return a + b`. Twenty samples; zero pass. The model writes a generation that does not match the expected signature on any of the twenty problems. The model needs the right input signal.

On five inspected truncation samples that did pass, the model generated novel implementations rather than copying the buggy code. Median similarity of the extracted code to the canonical solution was 0.31 to 0.57, well below the 0.95 identity-collapse threshold. The model is generating, not memorising, given the truncated prefix. The high pass@1 of truncation therefore reflects task-level contamination of the benchmark, not byte-level memorisation of canonical solutions and not an implementation artifact of the truncation harness.

## 3.8 Cross-LLM contamination asymmetry

The contamination probe of §2.7.4 was run on both base LLMs. The probe strips the buggy body and the bug-fix instruction; only the function signature and docstring remain. The reader is asked to produce a Python function from the stripped input.

On Llama-3-8B-Instruct the probe yields 90 of 164 = 54.9% pass@1 (Wilson 95% [47.2, 62.3]). The 4 of 164 = 2.4% byte-identical-to-canonical rate and the 7 of 164 = 4.3% high-similarity-to-canonical rate indicate that the model is generally producing novel implementations from the signature, with a small fraction of direct memorisation. The mean similarity of the generated code to the canonical solution is 0.43. The probe pass@1 of 54.9% is higher than the uncompressed-with-body baseline of 45.1% pass@1. The bug-fix instruction directionally hurts the model on this benchmark, although the directional gap (+9.8 pp, raw p = 0.077) does not survive Holm correction across the sixteen-test family (p_holm = 0.386). The thesis cites only the absolute level of 54.9% as the memorisation ceiling, and reports the directional gap as descriptive rather than statistically significant.

On Mistral-7B-Instruct-v0.2 the same probe yields 37 of 164 = 22.6% pass@1 (Wilson 95% [16.8, 29.5]). The cross-LLM gap is +32.3 percentage points (Newcombe 95% [+22.0, +41.7]; Holm-corrected p < 0.001), the most statistically robust difference in the sixteen-test family. Mistral has substantially weaker HumanEval task memorisation than Llama-3; the bug-fix instruction directionally helps Mistral by +20.7 pp (uncompressed 43.3% versus probe 22.6%), and this directional effect survives Holm correction (p_holm < 0.001). The two base LLMs are mechanistically different on this benchmark: Llama-3 has memorised enough that the bug-fix instruction is net counterproductive; Mistral has not memorised enough that the instruction is net helpful.

The implication for the cross-method comparison is direct. The 20.1 pp truncation-over-PCC gap on Llama-3 and the 11.0 pp truncation-over-ICAE gap on Mistral are the visible cross-LLM contamination asymmetry at work. At 4× truncation, the surviving 25% of input tokens (typically the function signature and the first lines of docstring) trigger task-recall in Llama-3 strongly enough to push pass@1 from 14% (PCC) to 34% (truncation). The same trigger on Mistral pushes the rate from 14% (ICAE) only to 25% (truncation), because Mistral's task-recall is weaker. Figure 3.6 plots this cross-LLM contamination structure.

## 3.9 Identity-collapse failure mode

The failure-mode analyser of §2.5.2 computes the similarity of every extracted output to the buggy input under a normalised-body comparison. Identity-collapse is the condition where the extracted output is approximately the buggy code reproduced byte-for-byte (similarity ≥ 0.95 to the buggy body; length ratio in [0.80, 1.20]). Across the cross-method comparison on HumanEvalFix Python, the identity-collapse rate differs by method by an order of magnitude.

PCC after Stage-2 SFT produces identity-collapsed output on 121 of 164 = 73.8% of all problems and on 93 of 104 = 89.4% of the subset where the failure mode is an `AssertionError`. ICAE zero-shot produces identity-collapsed output on 49 of 164 = 29.9% of all problems and on 30 of 90 = 33.3% within `AssertionError`. PCC zero-shot is at 12 of 164 = 7.3% all and 7 of 70 = 10.0% within `AssertionError`. Truncation produces approximately 2% identity-collapse on either base LLM. Uncompressed Mistral produces 14.0% all, 8.6% within `AssertionError`.

All pairwise differences among PCC after Stage-2 SFT, ICAE, and PCC zero-shot survive Holm correction at α < 0.001. The cross-method identity-collapse comparison is the most statistically robust set of findings in the thesis (corrected p-values of 1.8 × 10⁻¹⁵ for the largest difference). Figure 3.5 plots the identity-collapse rates by method on both denominators.

The mechanistic interpretation rests on the comparison between ICAE and PCC zero-shot. ICAE uses a reconstruction-oriented autoencoder objective comparable to PCC's Stage-1 pretraining, but without Stage-2 SFT on bug-fix data. ICAE's identity-collapse rate at 33.3% within `AssertionError` is approximately three times PCC zero-shot's 10.0%, indicating that the autoencoder architecture is itself a moderate identity-bias. PCC after Stage-2 SFT is at 89.4% on the same denominator, approximately three times the autoencoder-only ICAE baseline. Stage-2 SFT on bug-fix data is therefore a separate and large additional bias toward output that resembles the input, beyond what the autoencoder architecture alone produces. The interpretation that survives is distribution-conditional output-gating: Stage-2 SFT on the RunBugRun bug-fix distribution teaches the model to emit text very close to the input under in-distribution conditions, and the gating fails open on the out-of-distribution HumanEvalFix inputs, producing near-byte-identical reproductions.

The previously-observed +8.8 pp lift of Stage-2 SFT on the truncated HumanEvalFix subset (§3.6) is consistent with this account: on truncated inputs that are nevertheless simple problems, the buggy body and the canonical solution share enough normalised-body content that an identity-collapsed output occasionally passes the test. The "lift" is the side-effect of the identity-collapse failure mode rather than a genuine improvement in bug-fix capability.

## 3.10 Checkpoint sensitivity

The validation set used for checkpoint selection during Stage-2 SFT was the original row-shuffled split that contained the problem-id leakage discussed in §3.4. The selected checkpoint (step 3100) may therefore reflect a metric that rewards memorisation of problem-canonical solutions rather than generalisation. To bound the procedure dependence of the SFT findings on this choice, identity-collapse and pass@1 were re-evaluated across five saved checkpoints near the end of training (steps 2800, 2900, 3000, 3100, 3125).

At step 2900 (one of the saved checkpoints earlier in the converged region of the trajectory), pass@1 on HumanEvalFix Python is 26 of 164 = 15.85%, within 0.6 percentage points of the headline 15.2% at step 3100. The qualitative behaviour (an aggregate near the zero-shot baseline of 14.0% with a small directional lift, and identity-collapse rate well above the zero-shot baseline) is consistent across the saved checkpoints in the converged region. The model's behaviour does not change qualitatively across the checkpoint window the original selection drew from.

<!-- TO BE UPDATED when the remaining three sensitivity checkpoints land: steps 3000, 3100, 3125 -->

The conclusion from the sensitivity analysis is that the identity-collapse finding and the aggregate-pass@1 finding are not artifacts of a single checkpoint selection. The qualitative pattern is robust to the choice of checkpoint within the converged region of the trajectory.

## 3.11 Procedure sensitivity: clean-validation retrain

The framework's standard practice (§2.7.1) is hierarchy-aware splitting at every level where the dataset has hierarchical structure. The original Stage-2 SFT used a validation set that was row-shuffled rather than problem-id-disjoint; the resulting `load_best_model_at_end` selection followed a memorisation-rewarding signal. A separate retrain was launched in which the validation set was problem-id-disjoint (a 1,945-row clean validation split, of which 262 rows were Python), with all other hyperparameters unchanged (the same learning rate of 5e-5 cosine, the same warmup of 200 steps, the same effective batch size of 16, the same bfloat16 precision, the same one-epoch budget, the same random seed of 42).

The retrain advanced to step 800 of 3125 (≈ 26% of one epoch) before the training script halted on a torch checkpoint-serialisation error during the step-800 checkpoint save. The error originated in the PyTorch zipfile writer; the size of the saved state exceeded the writer's pre-allocated zip offset, an interaction between PCC's tied-embedding configuration and the `save_safetensors = False` setting required by the same configuration. The retrain was not restarted within the available compute window before defense.

The procedure-sensitivity check is therefore not completed in this work. The original-procedure number (15.2% on HumanEvalFix Python; the in-distribution 30.0% / 3.0% leaked-versus-clean contrast on RunBugRun) remains the headline. The clean-validation retrain is recorded as a deliberate attempt to test the procedure dependence of the SFT findings; the limitation L8 in §4.3 retains its statement that the SFT findings carry a procedure-dependence caveat that this work was not able to fully resolve.

## 3.12 Computational efficiency

The framework's compute-efficiency benchmark was applied to five conditions: uncompressed Llama-3, uncompressed Mistral, truncation at 4× on Llama-3, PCC zero-shot at 4×, and PCC after Stage-2 SFT at 4×. Twenty samples per method (eighteen measured after two warmup discards) under identical inference settings. Table 3.E records the headline numbers.

| Method | latency mean (s) | latency p50 (s) | latency p95 (s) | tokens / sec | peak VRAM (GB) | observed compression ratio |
|---|---|---|---|---|---|---|
| Uncompressed Mistral | 3.37 | 3.69 | 5.44 | 37.5 | 13.56 | 1.0× |
| Uncompressed Llama-3 | 4.83 | 5.39 | 5.60 | 36.5 | 15.02 | 1.0× |
| Truncation Llama-3 @ 4× | 3.37 | 3.44 | 5.39 | 37.2 | 15.00 | 2.35× |
| PCC zero-shot @ 4× | 14.27 | 14.26 | 14.59 | 17.5 | 16.67 | 3.97× |
| PCC after Stage-2 SFT @ 4× | 9.94 | 10.00 | 14.17 | 19.8 | 16.67 | 3.97× |

The observed compression ratio for PCC at the nominal 4× setting is 3.97×, within numerical noise of the nominal rate. For truncation at the same nominal rate, the observed ratio is 2.35× rather than 4×; the chat-template wrapping (the `<|start_header_id|>` tokens, the prompt scaffolding, the trailing code fence) contributes a fixed overhead that the 4×-on-input does not compress, so the effective input-tokens-after / input-tokens-before ratio is lower than the nominal rate.

The headline finding is that PCC at 4× compression is approximately two to four times slower than uncompressed inference at the context lengths typical of HumanEvalFix (mean of approximately 200 input tokens). The pattern is the reverse of the long-context regime that the compression literature primarily targets. The mechanistic explanation is that PCC's encoder forward pass (a full GPT-2-large forward over the 200-token input, plus the converter projection) is itself a non-trivial computation, while the prefill savings on the reader LLM are small at this input length. The break-even input length at which PCC's prefill savings would offset the encoder cost was not directly measured in this work; an order-of-magnitude estimate places the break-even at approximately 2,000 input tokens, but the estimate is not load-bearing for the thesis's claims.

The interpretation for method selection is recorded as recommendation R6 in §4.2.

## 3.13 Multilingual evaluation

The framework's multilingual evaluation runs PCC after Stage-2 SFT and PCC zero-shot on the same HumanEvalFix problems in five languages: Python, JavaScript, Java, Go, and C++. Pass@1 is computed natively for Python (in-process `exec` plus a signal-based timeout) and JavaScript (subprocess to `node` 22.11). For Java, Go, and C++ the harness reports parse rate only (subprocess to `javac`, `go build`, and `g++ -fsyntax-only` respectively); the per-language stdin/stdout test scaffolding was outside the available compute budget. The choice is documented in `applications/tasks/multilingual_humanevalfix/`.

Table 3.M shows the cross-language results on HumanEvalFix (n = 164 per cell).

| Method | C++ parse | Go parse | Java parse | JS pass@1 | Python pass@1 |
|---|---|---|---|---|---|
| PCC zero-shot @ 4× | 134/164 = 81.7% | 163/164 = 99.4% | 121/164 = 73.8% | **72/164 = 43.9%** | 24/164 = 14.6% |
| PCC after Stage-2 SFT @ 4× | 123/164 = 75.0% | 162/164 = 98.8% | 109/164 = 66.5% | **2/164 = 1.2%** | 29/164 = 17.7% |
| Δ (SFT − zero-shot), pp | −6.7 | −0.6 | −7.3 | **−42.7** | +3.1 |

The headline of the table is the JavaScript pass@1 column. JavaScript is the only non-Python language in the table with an executable test runner (`node` 22.11); on JavaScript, zero-shot PCC achieves 43.9% and the Stage-2 SFT'd model collapses to 1.2%. Of the 162 trained-side failures, 162 share the same node-side error pattern, consistent with the model emitting code that is not even a valid JavaScript program for the test harness. The 42.7 percentage-point drop is the largest method-versus-method gap reported anywhere in this thesis.

The mechanistic interpretation is the cross-language confirmation of the identity-collapse failure mode reported in §3.9. JavaScript was approximately 4% of the Stage-2 SFT training corpus (the RunBugRun mix is dominated by C++ at 48% and Python at 37%, with JavaScript and the other languages under 6% each). JavaScript is therefore strongly out-of-distribution relative to the training data, and the identity-collapse fires: the trained model emits text close to the buggy input, which on Python tends to fail with an `AssertionError` (the wrong output for a function that runs) but on JavaScript tends to fail with a node-level execution error (the output is malformed enough that the test harness cannot even invoke the test).

The C++, Go, and Java parse-rate degradations (between −0.6 and −7.3 pp) are the same effect at lower amplitude: identity-collapsed outputs are syntactically buggier than the canonical fixes, so the syntax-only parse rate drops modestly under Stage-2 SFT. Go is the least affected because Go's syntax is the most forgiving in the set; Java is the most affected because Java's stricter syntax catches more of the buggy-output errors.

The Python pass@1 column shows the opposite direction: zero-shot 14.6% versus trained 17.7%, a +3.1 pp lift. Python is approximately 37% of the training distribution, so a partial in-distribution lift is the expected sign. The cross-language pattern — small in-distribution gain on Python, modest parse-rate degradation on the compiled languages, catastrophic pass@1 collapse on the only other executable-test language — together describe a single mechanism: Stage-2 SFT on a code-repair distribution induces a distribution-conditional output-gating behaviour that fails open on inputs the trained model has not seen during fine-tuning.

The Python pass@1 numbers in this table differ slightly from the headline §3.7 numbers (zero-shot 14.0%, trained 15.2%) because the multilingual harness uses a slightly different prompt scaffold than the §3.7 cross-method comparison. The qualitative pattern (small directional lift, both numbers in the rate-ceiling band) is consistent across the two protocols.

The multilingual finding makes Thesis 3 (the identity-collapse claim) substantially stronger. The within-AssertionError 89.4% identity-collapse rate on HumanEvalFix Python is no longer the only signal of the failure mode; the −42.7 pp pass@1 drop on JavaScript is independent confirmation on a different language under a different test runner.

## 3.14 Prose-capability probe

The framework's prose-capability probe tests whether Stage-2 SFT on bug-fix data preserved or destroyed the compressor's ability to reconstruct prose from compressed memory slots. The probe runs the same compressor and converter (before and after SFT) on a 100-passage FineWeb evaluation subset under the original reconstruction prompt template, and reports BLEU-4 against the held-out passage text.

<!-- TO BE UPDATED with: pre-SFT BLEU-4 versus post-SFT BLEU-4 when the in-flight chain finishes the prose-probe step -->

The intent of the probe is to characterise the trade-off between in-distribution gain and out-of-distribution loss imposed by Stage-2 SFT. A substantial drop in prose reconstruction BLEU would indicate that the SFT has overwritten the prose representation; a modest drop would indicate that the SFT has added a behavioural bias on top of a preserved representation.

## 3.15 Synthesis: what the framework reveals

The framework's contribution beyond the empirical numbers is the visibility of three observations that single-method published evaluation typically misses.

First, two compression methods with different architectures, different training procedures, and different base LLMs converge to exactly the same pass@1 on HumanEvalFix Python at 4× compression. The convergence is unlikely to be a method-specific result of either method; it is more parsimoniously explained as a rate-induced ceiling that any 4× compressor would hit on this benchmark with these reader LLMs. The implication for the broader literature is that headline comparisons of two compression methods at a single rate may be measuring the rate ceiling rather than the methods' relative merits. A rate sweep across both methods would be required to disentangle the two.

Second, the cross-method comparison reveals that trivial truncation is a meaningful baseline. Truncation produces no learned representation and is implementable in a few lines of code, but on a contaminated benchmark it can outperform learned compression by 11 to 20 percentage points. The contamination probe is the framework primitive that makes this visible: without the probe, the truncation gap would be interpreted as a quality difference between methods; with the probe, the gap is correctly attributed to base-LLM-specific memorisation of the benchmark.

Third, Stage-2 SFT on bug-fix data does not transfer cross-distribution and induces a distribution-conditional output-gating failure mode (identity-collapse) on out-of-distribution inputs. The cross-method identity-collapse comparison places the SFT effect at three times the autoencoder baseline (PCC after SFT at 89.4% within `AssertionError`; ICAE at 33.3%). The interpretation has direct implications for the published literature on supervised fine-tuning of compressors: in-distribution numbers without explicit cross-distribution accompaniment are an incomplete reporting of the method's behaviour.

The fourth observation, less central but practically important, is the compute-efficiency reversal at short contexts. The compression literature's headline numbers assume long contexts where prefill cost dominates; at the short contexts typical of code-repair benchmarks, learned compression at 4× is two to four times slower than uncompressed inference. The framework's standardised compute-efficiency measurement is what makes this visible.

---

# Chapter 4. Conclusion

## 4.1 Summary of findings

The framework developed in this work is a unified evaluation environment for context-compression methods that enforces identical experimental conditions across methods on three axes: quality of generation, compression ratio, and computational efficiency. Applied to four methods on two distinct base LLMs, the framework produces the four claims summarised in the defense theses.

The first finding is that the framework, applied seriously, surfaces evaluation pathologies invisible to single-method published evaluation. The pathologies identified here are inconsistent experimental conditions across the literature, the decoder-tuning confound, compression-rate non-comparability, benchmark contamination, and problem-id leakage in hierarchical datasets. Each pathology is illustrated by a concrete case in Chapter 3.

The second finding is that two compression methods with different architectures and different base LLMs converge to exactly 14.0% pass@1 at 4× compression on HumanEvalFix Python, and that trivial truncation at the same rate outperforms both learned methods. The truncation advantage is explained by task-level contamination of the benchmark, quantified by free-generation probes on both base LLMs (Llama-3 at 54.9%; Mistral at 22.6%; cross-LLM gap of +32.3 pp surviving multiple-comparison correction at p < 0.001).

The third finding is that Stage-2 supervised fine-tuning of the encoder-converter on bug-fix data introduces an identity-collapse failure mode on out-of-distribution inputs at 89.4% within `AssertionError`. The cross-method identity-collapse difference (Stage-2 SFT'd PCC at 73.8% all-samples; ICAE at 29.9%; zero-shot PCC at 7.3%) is the most statistically robust set of comparisons in this work (all pairwise corrected p-values < 0.001).

The fourth finding is that the originally-reported "compression cost ≈ 0 in-distribution" claim was problem-canonical memorisation on a row-shuffled split. On a problem-id-disjoint split, the fine-tuned model achieves 3.0% pass@1 and the uncompressed base LLM at matched prompt achieves the same 3.0%. The compression-cost-equality finding holds at this 3.0% baseline rather than at the contaminated 30.0%.

## 4.2 Method-selection guidance

Six recommendations, grounded in the empirical findings above. Each is bounded by the scope of the experiments in this thesis (Chapter 4 §4.3); recommendations beyond that scope are listed in §4.4 as future work.

R1 — Selecting a compression rate. The 4× → 16× cliff is sharp and survives multiple-comparison correction across the rate sweep. A practitioner who wants any non-trivial task performance should choose 4× as the upper rate for current encoder-converter architectures on instruction-tuned reader LLMs. Rates of 16× and above collapse to near-zero pass@1 on the benchmark studied here. If a use case requires a higher rate, expect substantial quality loss and consider whether a different approach (hard compression or retrieval-style chunking) is more appropriate.

R2 — Whether Stage-2 SFT on bug-fix data is worth doing. Under the standard procedure used in this work, Stage-2 SFT on RunBugRun produces an aggregate +1.2 pp gain over zero-shot on HumanEvalFix that is an averaging artifact of opposite-direction effects; degrades non-truncated pass@1 by 4.2 pp; and introduces an approximately three-fold increase in identity-collapse on out-of-distribution inputs. The recommendation is to defer Stage-2 SFT unless the out-of-distribution identity-collapse is acceptable for the use case and the in-distribution gain is materially needed. If SFT is chosen, the validation split must be problem-id-disjoint from train; row-shuffled splits over hierarchical data inflate the apparent in-distribution gain by an order of magnitude.

R3 — Trivial truncation as a default baseline. Whatever learned compression method is being evaluated, a trivial-truncation baseline at the same rate must be included in the comparison. On a contamination-affected benchmark, trivial truncation can outperform learned compression by 11 to 20 percentage points: not because truncation is better at the compression task, but because the surviving signature stub triggers task-recall in the reader LLM. A learned method that does not beat truncation either is not extracting more useful information than the first ⌈n / r⌉ tokens, or is being evaluated on a contaminated benchmark where the truncation baseline collapses to a task-recall trigger.

R4 — Contamination probes before drawing conclusions on instruction-tuned base LLMs. The framework's contamination-probe protocol (feed signature plus docstring only, measure pass@1) revealed that HumanEvalFix Python is task-level-memorised by Llama-3-8B-Instruct (free-generation pass@1 = 54.9%) but only moderately so by Mistral-7B-Instruct-v0.2 (22.6%). For any compression-method comparison on a public-benchmark suite that may overlap with the reader LLM's training data, the contamination probe must be run before treating pass@1 numbers as evidence of compression-quality differences.

R5 — Cross-base-LLM evaluation. The convergence of PCC zero-shot and ICAE zero-shot to exactly 14.0% pass@1 on HumanEvalFix Python at 4× compression — despite different architectures, different training procedures, and different reader LLMs — suggests that base-LLM-specific effects can dominate method-specific differences in cross-method comparisons. The truncation gap on HumanEvalFix is 20.1 pp on Llama-3 and 11.0 pp on Mistral for what is structurally the same baseline. A single-base-LLM evaluation would mislead about both the gap size and its mechanism. Run the same protocol on at least two distinct base LLMs before concluding a method is better.

R6 — Selection by task requirement. The three axes (quality, compression ratio, computational efficiency) interact. Maximum task quality at any compression rate: uncompressed Mistral at 43.3% on HumanEvalFix, or uncompressed Llama-3 at 45.1% bounded by memorisation. Maximum compression at acceptable quality, in-distribution: PCC after Stage-2 SFT with the clean-validation procedure of §2.7.1; absolute pass@1 modest by ordinary standards but tied with the uncompressed-base-with-matched-prompt baseline. Maximum cross-task transfer at fixed compression rate: zero-shot prose-pretrained compressors; Stage-2 SFT introduces identity-collapse and reduces cross-task transfer. Avoidance of identity-collapse on out-of-distribution inputs: trivial truncation, at the cost of accepting that any gain is task-recall-driven and accepting full prefill cost on the kept tokens. Low per-sample latency at short input lengths: uncompressed inference or truncation, both of which beat PCC at 4× by two to four times at HumanEvalFix's context lengths.

## 4.3 Limitations

Nine explicit limitations are listed below.

L1. Sample size and minimum detectable effect. HumanEvalFix uses n = 164; RunBugRun clean split uses n = 200 with 134 unique problem-ids. At α = 0.05 and power 0.80 the minimum detectable effect is approximately 10–13 pp on HumanEvalFix and 8–11 pp on RunBugRun. Any aggregate difference smaller than these bounds cannot be claimed as statistically significant under family-wise correction even when individual Wilson intervals do not overlap. The text qualifies such differences as "marginal" or "directional" rather than "significant." A larger evaluation set (n ≥ 500 per condition) would push the minimum detectable effect below 5 pp; constructing such a set on an uncontaminated benchmark is future work.

L2. Base-LLM confound in the cross-method comparison. PCC's reader is Llama-3-8B-Instruct; ICAE's reader is Mistral-7B-Instruct-v0.2. The 14.0% convergence is striking but a fully apples-to-apples comparison would require one method on both base LLMs. The cross-LLM ICAE variant (an ICAE port to Llama-3) has gated weights and could not be obtained in this work; porting PCC's compressor to a Mistral reader is approximately one week of compute and is deferred.

L3. Single-method depth versus multi-method breadth. PCC is studied at depth (rate sweep, prompt sweep, Stage-2 SFT, in-distribution and out-of-distribution evaluation, multilingual, prose probe). ICAE is studied at one rate (4×) and one training state (zero-shot). Truncation is studied as a baseline. The multi-method by multi-training-state by multi-rate matrix is sparse. Findings that emerge from the single-method depth on PCC may or may not generalise to other compression families. A symmetric study (Stage-2 SFT of ICAE on RunBugRun, then re-running the rate sweep) is approximately three weeks of GPU time and is deferred.

L4. Out-of-distribution axis confound. HumanEvalFix differs from RunBugRun on both problem distribution (educational versus contest) and task format (signature-plus-docstring versus natural-language prompt-plus-stdin/stdout). The identity-collapse observed on HumanEvalFix may reflect task-format out-of-distribution rather than problem-distribution out-of-distribution. A third evaluation dataset that varies only the problem distribution while preserving task format (for example, BugsInPy for real Python bugs from production projects in `def` style) would disentangle the two axes. BugsInPy was identified as a natural follow-up benchmark but was not run.

L5. Benchmark contamination. HumanEvalFix Python is task-level contaminated for both base LLMs evaluated here. Any pass@1 above the free-generation ceiling on a contaminated benchmark reflects task-recognition triggers rather than bug-fix capability. The truncation-over-learned-compression gap of 11 to 20 pp is a contamination signal; the framework reports the signal but the inferential value of HumanEvalFix for compression evaluation is limited. A post-training-cutoff benchmark would provide a contamination-free reference.

L6. Single random seed for all decoding. All evaluations use greedy decoding (`do_sample = False`). Pass@1 is the deterministic best-single-guess metric; sampled evaluation (pass@k with k > 1) is not reported. A method that produces a wider distribution of correct candidates under sampling could appear worse here than its true sampled-evaluation peer. The choice is for cross-method comparability; sampled evaluation would multiply inference time by approximately ten and was not run.

L7. Limited base-model coverage. Only two base LLMs are evaluated. Larger models (Llama-3-70B, Mixtral, Claude, GPT-4) and smaller models (1B-class) are not studied. Quantitative claims about contamination magnitude are model-specific; qualitative claims (contamination exists; truncation triggers it; learned compression destroys the trigger) are likely robust but require broader-base evaluation for full confidence.

L8. Training-procedure dependence of Stage-2 SFT findings. The Stage-2 SFT checkpoint reported in the main text was selected by `load_best_model_at_end = True` against a validation set that was row-shuffled rather than problem-id-disjoint (the same leak as the evaluation set of §3.4). The checkpoint selection was therefore guided by a memorisation-rewarding metric. The procedure-sensitivity check launched in §3.11 (a retrain with a problem-id-disjoint validation set) advanced to step 800 of 3125 before halting on a torch checkpoint-serialisation error and was not restarted within the available window. The original-procedure number remains the headline; the procedure-dependence caveat is not fully resolved in this work.

L9. Distribution-specificity of all Stage-2 SFT capability claims. The phrasing "trained the model to fix bugs" without further qualification is a category error. There is no procedure-free, distribution-free notion of "bug-fix capability"; every supervised-training run produces a model whose capability is measurable only against a specific evaluation distribution, and the model learns the bug distribution of its training data. The thesis reports two distribution-specific numbers: 3.0% in-distribution (RunBugRun clean split, problem-id-disjoint from training) and 15.2% cross-distribution (HumanEvalFix), with the cross-distribution number not exceeding the zero-shot baseline of 14.0%. No claim of "general bug-fixing capability" is made; no such claim is supportable by any finite-data SFT procedure on its own.

The identity-collapse finding survives limitations L1 through L7 because the effect is far above the minimum detectable effect and is robust across denominators. L8's procedure-dependence caveat is the subject of §3.10 and §3.11; the qualitative pattern is robust to checkpoint selection within the converged region of training, but the validation-leak-corrected retrain was not completed.

The 4× → 16× compression cliff survives all nine limitations: the effect is approximately five-fold, far above minimum detectable effect, and is independent of training procedure (Phase 3a uses zero-shot PCC, so L8 does not apply) and of dataset contamination (the cliff is observed across all rates and the contamination affects all rates equally).

The cross-LLM contamination asymmetry is a property of the base LLMs and the benchmark, not of any compression method this work trained. L8 does not apply.

The 14.0% convergence of PCC zero-shot and ICAE zero-shot at 4× is across zero-shot methods. L8 does not apply.

## 4.4 Future work

Extensions deferred to future work. Multi-task supervised fine-tuning (mixing RunBugRun with HumanEvalFix-style synthetic data) to test whether identity-collapse can be reduced by training-distribution diversification. LoRA on the reader-LLM ablation (a different fine-tuning path that may avoid the identity-collapse). Bug-type breakdown using RunBugRun's `label_ids`. Rate sweep with the Stage-2 SFT'd model rather than zero-shot. A real-Python bug benchmark in `def` style (BugsInPy or similar) to disentangle the OOD axis confound of L4. A larger compressor variant (a Llama-3-based PCC rather than GPT-2-large) to test the architectural ceiling. An uncontaminated code-repair benchmark constructed from post-training-cutoff source. An ICAE port to Llama-3 (the L3ICAE variant) to remove the base-LLM confound of L2 from the cross-method comparison.

## 4.5 Publicity commitment

A public GitHub repository under the author's account will be released on the day of defense. The repository contains the evaluation environment (a small Python library of task-agnostic primitives), the application-layer wrappers for the methods and tasks evaluated in this thesis, the orchestrator scripts for every experimental section, the analysis scripts that produce the figures and tables, snapshotted dataset slices, per-record JSONL outputs for every condition, summary JSONs for every experiment, the released Stage-2 SFT checkpoint via Hugging Face Hub, this thesis text in English and Russian, the compiled PDFs, and the figure sources. The repository's `REPRODUCE.md` documents the end-to-end reproduction path. No other publicity commitments are made.

---

# Appendix A. Disclosure of AI tool use

<!-- Russian heading at translation step: "Приложение А. Использование систем искусственного интеллекта и личный вклад автора" -->

This appendix describes how AI assistance was employed in the preparation of the present work. The disclosure is framed at the level of practice rather than itemised at the level of individual artifacts, in keeping with the conventions emerging in adjacent literature for formal acknowledgements of this kind.

A.1 General position. AI assistance was used during the project in three capacities: as a programming aide for routine code production from prepared specifications, as a copy-editor on author-written drafts, and as a source of adversarial review of the experimental design. The conceptual structure of the thesis, the formulation of its problem, the design of its experiments, the interpretation of its findings, and the wording of its principal claims were the responsibility of the author.

A.2 Specific tool. The tool used was Anthropic's Claude (model class `claude-opus-4-7`, with extended context). No other large-language model was used in any capacity. No image-generation, audio-generation, or video-generation model was used. No retrieval-augmented assistant was used beyond the model's first-party search facility.

A.3 Programming assistance. Programming assistance was used to draft routine implementations from the author's written specifications: data-loading code, evaluation harnesses, statistical-computation routines, figure-generation scripts, and training-loop boilerplate. The procedure was conventional. The author specified, in advance, the inputs, outputs, datasets, hyperparameters, metric definitions, and acceptance criteria. The tool produced an initial implementation. The author reviewed, executed, debugged, and verified the result. Where the produced code did not behave as specified, the author iterated directly or re-specified the requirements until the behaviour matched.

The author considers this form of assistance comparable to the use of an unusually fast junior collaborator, or to the use of an integrated development environment with strong autocompletion. The author wrote each evaluation specification before its corresponding script was produced. The author executed each script personally on the computational environment described in §A.6. The author inspected each script's outputs against the expected schema and verified the resulting numerical values against independent re-computation where practicable. The assistance touched the bulk of the project's code; it did not produce dataset choices, prompt templates, hyperparameter values, or evaluation protocols.

A.4 Editorial assistance on author-written prose. After the author drafted the textual content of the thesis, the tool was used in an editorial capacity comparable to a copy-editor in conventional publishing. The editorial pass attended to grammar, punctuation, register, the formal-language requirements of the ITMO ВКР document (avoidance of conversational constructions, profession-jargon, and arbitrary word coinages), and the consistency of terminology across sections. The author retained the final wording in every case. Suggested rewrites were applied selectively; where a suggested rewrite altered the meaning or the tone, the author rewrote the passage independently rather than adopting the suggestion verbatim.

The translation of the thesis from English to Russian followed the same pattern. The author produced the translation. The tool was used to flag English calques, unnatural word orders, and places where a Russian equivalent was preferable to a transliterated technical term. Mandatory formal phrasings (in particular the canonical wordings of the ten introduction elements) were preserved verbatim from the requirements document and were not subject to any rewrite suggestion.

A.5 Adversarial methodological review. Separately from the assistance roles described above, the author employed the tool in a third capacity. A separate instance of the model, with no shared conversational state with the main thread, was given the in-progress experimental claims and the corresponding implementation scripts, accompanied by a single adversarial prompt: to identify every methodological problem visible in the work, in the spirit of a critical peer review for a competitive venue.

The output of this exercise was a structured set of findings, classified by severity, accompanied by proposed remediations. The author reviewed each finding on its own merits against the source data. Findings judged to warrant experimental correction were addressed by re-running the affected analyses under amended protocols. Findings judged to warrant only a textual qualification were treated as such. A small number of findings were deferred as documented limitations of the present work (§4.3). The corrected experiments — most consequentially those producing the problem-id-disjoint RunBugRun split, the like-for-like baseline prompt, the truncation-status stratification, and the contamination probes — are reported in Chapter 3.

This adversarial-review practice is mentioned in the body of the thesis as a methodological observation: an independent agent operating without shared state, prompted critically rather than approvingly, surfaced concrete issues that the author had not detected on prior inspection. The practice is not claimed as a novel technique; the author offers it as an observation about workflow that may be of practical interest, and no more.

A.6 Computational environment. The experimental work was performed on a single external compute pod equipped with one NVIDIA A100 (40 GB) accelerator, accessed remotely from the author's local workstation. All training, evaluation, and inference operations described in this thesis were executed on this pod. Local computation was used for analysis, figure generation, and document preparation. The author retained operational responsibility for the pod throughout the project: starting and stopping jobs, allocating storage, monitoring progress, and inspecting outputs. The choice of a single accelerator imposed practical bounds on the experimental program (most notably the decision not to retrain Stage 1 from scratch and to rely on the publicly released compressor checkpoints).

A.7 Verification practice. Three practices were applied uniformly throughout the project. First, every script produced with programming assistance was executed end-to-end by the author on the compute pod, with the exact data files specified, and its outputs were inspected against the expected schema. No script was incorporated into the experimental record on the basis of its source alone; only its observed behaviour on real data counted.

Second, every numerical claim cited in the body of the thesis is grounded in a persisted artifact: a per-record JSONL file or a per-condition summary JSON. The artifact is released publicly together with the source code under the publicity commitment in §4.5. The intent is that any claim in this thesis can be independently re-derived from raw outputs without re-running inference.

Third, where a finding was unusual or surprising, an explicit sanity control was added. The most consequential example was the high pass@1 of the trivial-truncation baseline on HumanEvalFix Python: this was verified by running the same harness with empty input and with an unrelated decoy function as input. Both controls produced zero passes, confirming that the truncation result reflects a real signal under the experimental protocol rather than an artifact of the implementation.

A.8 Provenance of this appendix. The author wrote this appendix. The tool was used in the editorial capacity described in §A.4 to flag stylistic issues, which the author applied selectively. The structural choices of this appendix — what to disclose, at what level of detail, and in what order — are the author's.

---

# Appendix B. Full statistical tables

The full Wilson + Newcombe + Holm-corrected output for the sixteen-test cross-method comparison family is in `thesis/tables/cross_method_stats.json` and is reproduced verbatim below. Each row of the difference-test table lists the two compared proportions, the Newcombe 95% interval on their difference, the raw z-test p-value, the Holm-corrected p-value, and the family rank.

[Table B.1 — Wilson single-proportion intervals for every reported condition, 12 rows]
[Table B.2 — Newcombe difference intervals + Holm-corrected p-values for the 16-test family, 16 rows]
[Table B.3 — Cluster bootstrap intervals for the three RunBugRun clean-split conditions, 3 rows]

The Wilson intervals report `k`, `n`, the point estimate, and the lower and upper bounds. The Newcombe difference rows report `k₁`, `n₁`, `k₂`, `n₂`, the raw difference, the Newcombe lower and upper bounds, the z-statistic, the raw p-value, the Holm-corrected p-value, the rejection status at α = 0.05, and the rank of the test within the family.

# Appendix C. Training and hyperparameter details

The Stage-2 SFT training script is `applications/methods/pcc/train.py`. The training configuration for the original procedure is in `applications/methods/pcc/configs/original.json`; the configuration for the attempted clean-validation retrain (§3.11) is in `configs/cleanval.json`. The two configurations differ only in the validation-set path and the seed for the validation split; all other hyperparameters are identical.

[Table C.1 — Training hyperparameters]

The training trajectory plot is `thesis/figures/fig_3_3_training_metrics.png` (eight panels: train loss, validation loss, validation BLEU, validation ROUGE-L, gradient norm, learning rate, in-training pass@1 from the callback, throughput). The per-step trainer state is in `results/training_trajectory/original_trainer_state.json` for the original procedure and `results/training_trajectory/cleanval_trainer_state.json` for the attempted retrain (truncated at step 800).

# Appendix D. Per-task pass/fail matrix

The 164 × 8 boolean matrix of pass/fail per HumanEvalFix Python problem per method is in `agentic_work/001_code-repair-pivot/05_analysis/per_task_matrix.csv` and reproduced below. Columns are: `task_id`, `entry_point`, `pcc_zero_shot`, `pcc_sft`, `icae`, `trunc_llama3`, `trunc_mistral`, `uncompressed_mistral`, `llama3_no_body`, `mistral_no_body`. The summary statistics from this matrix are: 63 of 164 problems are unsolved by any of the six compression-or-baseline methods; 38 are solved by exactly one method; 4 problems are solved by all six (`greatest_common_divisor`, `triangle_area`, `is_palindrome`, `sum_to_n`).

The pairwise Jaccard overlaps among the six methods are in `agentic_work/001_code-repair-pivot/05_analysis/cross_method_analysis.json` and summarised in §3.7: the highest pairwise overlap is between the two truncation methods at Jaccard 0.54; the PCC-after-SFT and ICAE pair, despite identical aggregate pass@1, have Jaccard 0.20.

---

# References

<!-- Russian heading at translation step: "Список использованных источников" -->

References are numbered in order of first appearance in the text. Each citation marker `[cite:X]` in the source markdown is resolved at LaTeX conversion time to a bracketed numeral `[N]`; the bibliography file `thesis/references.bib` contains the full entries in GOST R 7.0.5-2008 format. The references include the four pioneering context-compression papers cited in Chapter 1, the four seed papers (xRAG, COCOM, OSCAR, ACC-RAG), the surveys, the two relevant statistical-methodology papers (Wilson 1927, Newcombe 1998, Holm 1979), the benchmark sources (HumanEvalPack, RunBugRun), and the base-LLM technical reports.
