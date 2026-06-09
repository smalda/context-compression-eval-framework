# Приложение F. Раскрытие использования ИИ-инструментов

*(Mandatory per ITMO ВКР criterion 12 (2025/2026 update): non-disclosure of AI-tool usage is treated as a form of plagiarism. The author makes this disclosure in good faith.)*

This appendix describes how AI assistance was employed in the preparation of the present work. The disclosure is intentionally framed at the level of practice rather than itemised at the level of individual artefacts, in keeping with the convention now emerging in adjacent literature for similar formal acknowledgements.

## F.1 General position

AI assistance was used during the project in three broad capacities: as a programming aide for routine code production from prepared specifications, as a copy-editor on author-written drafts, and as a source of adversarial review of the experimental design. None of these capacities included independent generation of the work's scientific content. The conceptual structure of the thesis, the formulation of its problem, the design of its experiments, the interpretation of its findings, and the wording of its principal claims were the responsibility of the author.

The author considers it more honest to disclose the use of AI tooling explicitly than to elide it. AI assistance of the kinds described below has become a routine accompaniment to applied machine-learning work, and the regulatory environment within which the present thesis is submitted has, for the 2025/2026 cycle, made such disclosure obligatory. The author endorses the principle behind the obligation and supplies the disclosure accordingly.

## F.2 Specific tool

The tool used was Anthropic's Claude (model class `claude-opus-4-7`, with extended context). No other large-language model was used in any capacity. No image-generation, audio-generation, or video-generation model was used. No retrieval-augmented assistant was used beyond the model's own first-party search facility. Where the present appendix refers simply to "the AI assistant" or "the tooling", it refers to Claude.

## F.3 Programming assistance

Programming assistance was used to draft routine implementations from the author's written specifications — data-loading code, evaluation harnesses, statistical-computation routines, figure-generation scripts, and the boilerplate of training loops. The procedure was conventional for this kind of assistance: the author specified, in advance, the inputs, outputs, datasets, hyperparameters, metric definitions, and acceptance criteria; the tool produced an initial implementation; the author reviewed, executed, debugged, and verified the result. Where the produced code did not behave as specified, the author iterated on it directly or re-specified the requirements until the behaviour matched.

The author considers this form of assistance comparable in kind to the use of an unusually fast junior collaborator, or to the use of an IDE with strong autocompletion: it accelerates the production of routine engineering artefacts but does not alter the experimental questions, the design choices, or the scientific conclusions that the artefacts serve. The author wrote each evaluation specification before its corresponding script was produced; the author executed each script personally on the computational environment described in §F.6; the author inspected each script's outputs against the expected schema and verified the resulting numerical values against independent re-computation where practicable.

This assistance touched the bulk of the project's code: evaluation pipelines, post-processing scripts, statistical routines, figure-generation code, and small auxiliary utilities. It did not produce dataset choices, prompt templates, hyperparameter values, or evaluation protocols — these were specified by the author prior to any tool invocation.

## F.4 Editorial assistance on author-written prose

After the author drafted the textual content of the thesis, the tool was used in an editorial capacity comparable to the role of a copy-editor in conventional publishing. The editorial pass attended to grammar, punctuation, register, the formal-language requirements of ITMO ВКР §8 (avoidance of conversational constructions, profession-jargon, and arbitrary word coinages), and the consistency of terminology across sections. The author retained the final wording in every case; suggested rewrites were applied selectively, and where a suggested rewrite altered the meaning or the tone the author rewrote the passage independently rather than adopting the suggestion verbatim.

The translation of the thesis from English to Russian followed the same pattern: the author produced the translation; the tool was used to flag English calques, unnatural word orders, and places where a Russian equivalent was preferable to a transliterated technical term per §8. Mandatory formal phrasings, in particular the canonical wordings of the ten Введение elements per §4, were preserved verbatim from the requirements document and were not subject to any rewrite suggestion.

## F.5 Adversarial methodological review

Separately from the assistance roles described above, the author employed Claude in a third capacity that warrants its own subsection. A separate instance of the model, with no shared conversational state with the main thread, was given the in-progress experimental claims and the corresponding implementation scripts, accompanied by a single adversarial prompt: to identify every methodological problem visible in the work, in the spirit of a critical peer review for a competitive venue.

The output of this exercise was a structured set of findings, classified by severity, accompanied by proposed remediations. The author reviewed each finding on its own merits against the source data. Findings judged to warrant experimental correction were addressed by re-running the affected analyses under amended protocols; findings judged to warrant only a textual qualification were treated as such; a small number of findings were deferred as documented limitations of the present work (§ Limitations). The corrected experiments — most consequentially those producing the cleaned problem-id-disjoint RunBugRun split, the like-for-like baseline prompt, the truncation-status stratification, and the contamination probes — are reported in Chapter 3.

This adversarial-review practice is itself mentioned in the body of the thesis as a methodological observation: an independent agent operating without shared state, prompted critically rather than approvingly, surfaced concrete issues that the author had not detected on prior inspection. The practice is not claimed as a novel technique; the author offers it as an observation about workflow that may be of practical interest to other researchers, and no more.

## F.6 Computational environment

The experimental work was performed on a single external compute pod equipped with one NVIDIA A100 (40 GB) accelerator, accessed remotely from the author's local workstation. All training, evaluation, and inference operations described in this thesis were executed on this pod. Local computation was used only for analysis, figure generation, and document preparation. The author retained operational responsibility for the pod throughout the project: starting and stopping jobs, allocating storage, monitoring progress, and inspecting outputs.

The choice of a single accelerator imposed practical bounds on the scope of the experimental program — most notably the choice not to retrain Stage-1 from scratch and to rely on the publicly released compressor checkpoints. Where these bounds shaped a methodological choice, the choice is identified in the relevant section of the main text.

## F.7 Verification practice

In a project that incorporates AI assistance to the degree described above, the trustworthiness of the resulting work rests on the verification practices that the author applies to the assisted outputs. Three practices were applied uniformly throughout the project.

First, every script produced with programming assistance was executed end-to-end by the author on the compute pod, with the exact data files specified, and its outputs were inspected against the expected schema. No script was incorporated into the experimental record on the basis of its source alone; only its observed behaviour on real data counted.

Second, every numerical claim cited in the body of the thesis is grounded in a persisted artefact — a per-record JSONL file or a per-condition summary JSON — that the author can produce on request and that will be released publicly together with the source code per the publicity commitment in the Conclusion. The intent is that any claim in this thesis can be independently re-derived from raw outputs without re-running inference.

Third, where a finding was unusual or surprising, an explicit sanity control was added. The most consequential example, the high pass@1 of the trivial-truncation baseline on HumanEvalFix Python, was verified by running the same harness with empty input and with an unrelated decoy function as input; both controls produced zero passes, confirming that the truncation result reflects a real signal under the experimental protocol rather than an artefact of the implementation.

The author considers the combination of these three practices — full execution, persistent artefacts, deliberate controls — to be the necessary counterpart of the assistance described in §§F.3–F.5. The disclosure of the assistance and the disclosure of the verification practices are equally part of the disclosure obligation.

## F.8 Provenance of the present appendix

The author wrote this appendix. The tool was used in the editorial capacity described in §F.4 to flag stylistic issues, which the author applied selectively in the wording above. The structural choices of this appendix — what to disclose, at what level of detail, and in what order — are the author's.
