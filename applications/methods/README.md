# Methods

Four context-compression methods evaluated in the thesis, each implemented as
a `CompressionMethod` subclass.

## Taxonomy

| Method | Modality | Query-dep. | Decoder state | Rate | Base LLM |
|---|---|---|---|---|---|
| PCC zero-shot | Soft (latent) | No | Frozen | 4× | Llama-3-8B-Instruct |
| PCC Stage-2 SFT | Soft (latent) | No | Frozen | 4× | Llama-3-8B-Instruct |
| ICAE zero-shot | Soft (latent) | Yes | LoRA-adapted | ~4× | Mistral-7B-Instruct-v0.2 |
| Truncation | Hard (prefix) | No | Frozen | 4× | Llama-3 or Mistral |
| Uncompressed | None (identity) | No | Frozen | 1× | Llama-3 or Mistral |

Each `method.py` is a thin wrapper; see `framework/core/method.py` for the
interface contract.

## Method files

- `pcc/method.py` — PCC inference wrapper. Loads from HF Hub or local checkpoint.
- `pcc/train.py` — Stage-2 SFT launcher (two configs: `original`, `cleanval`).
- `pcc/pass_at_one_callback.py` — Trainer callback for pass@1 during training.
- `icae/method.py` — ICAE-v2 inference wrapper (LoRA Mistral-7B).
- `truncation/method.py` — Hard prefix-truncation at fixed rate.
- `uncompressed/method.py` — No-op compression (full-context baseline).

## Method-selection recommendations (R1–R6)

These are distilled from `thesis/sections/recommendations.md` for a
method-author audience. The full rationale with supporting numbers is in the
thesis.

**R1 — Compression rate.** The 4× → 16× quality cliff is sharp and
survives multiple-comparison correction. Use 4× as the practical upper bound
for encoder-converter architectures of this type.

**R2 — Whether to SFT.** Stage-2 SFT on task-specific data introduces
identity-collapse on OOD inputs (PCC SFT: 73.8% overall, 89.4% within
AssertionError failures). Defer SFT unless in-distribution gain is needed
and OOD identity-collapse is acceptable. If SFT is used, the validation
split **must** be iid on the correct axis (problem-id-disjoint, not
row-shuffled): row-shuffled splits inflate apparent gains by ~27 pp.

**R3 — Truncation as a required baseline.** Include trivial truncation at
the same rate in every comparison. On HumanEvalFix Python, truncation beats
all learned methods by 11–20 pp — not because it is a better compressor, but
because the surviving prefix triggers task-recall in the base LLM. A learned
method that does not beat truncation either fails to extract more useful
information or is being evaluated on a contaminated benchmark.

**R4 — Run a contamination probe first.** On HumanEvalFix Python, Llama-3
achieves 54.9% pass@1 from the signature alone (no buggy body). Any
compression-method comparison on a benchmark that may overlap with the base
LLM's training data must include this probe before treating pass@1 as
evidence of compression quality.

**R5 — Evaluate on two base LLMs.** Method effects and truncation gaps
differ substantially between Llama-3 and Mistral (truncation gap: 20.1 pp
vs 11.0 pp on structurally identical baselines). A single-base-LLM evaluation
can be misleading about which method is better.

**R6 — Select by task requirement.** See `thesis/sections/recommendations.md`
for the full table. Summary: for maximum quality use uncompressed; for
in-distribution compressed inference with the least distribution-shift
artefact use PCC SFT with clean-val checkpoint selection; for OOD transfer
use zero-shot pretrained compressors; to avoid identity-collapse use
truncation.
