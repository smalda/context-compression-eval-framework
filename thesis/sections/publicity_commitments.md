# Publicity commitment

*(To be incorporated in the Conclusion as a short subsection. Required by ITMO ВКР Science track per `SKILL.md` and `faculty_track_evaluation_criteria.md`.)*

## P1. Public source-code release at the time of защита

A public GitHub repository under the author's account will be made available at the time of the defense, containing:

- All evaluation scripts referenced in this thesis (`pcc_phase2_reproduction.py`, `pcc_phase3a_*.py`, `pcc_phase3b_*.py`, including the post-audit re-experiments, the verification controls, the cross-method analysis, the statistical-fixes pass, and the figure-generation code).
- Configuration files for the Stage-2 SFT run (HF Trainer config, hyperparameters, seed values).
- All eval-output JSONL files (per-record raw outputs for every condition: PCC zero-shot, PCC SFT'd, ICAE, both truncation conditions, both uncompressed baselines, both contamination probes, multilingual sweeps) so that every numerical claim in this thesis can be independently re-derived without re-running inference.
- This thesis text (English and Russian versions) and figures.

The author makes no other publicity commitments at this time.
