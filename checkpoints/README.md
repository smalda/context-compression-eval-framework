# Checkpoints

Two Stage-2 SFT checkpoints are released on Hugging Face Hub.

## Original procedure (`HF_HUB_URL_ORIGINAL.txt`)

- **Checkpoint step:** 3100
- **Validation split:** row-shuffled (`iid_on=[]`)
- **HumanEvalFix Python pass@1:** 15.2%
- **Training config:** `applications/methods/pcc/configs/original.json`

## Clean-val procedure (`HF_HUB_URL_CLEANVAL.txt`)

- **Checkpoint step:** 2900
- **Validation split:** problem-id-disjoint (`iid_on=["problem_id"]`)
- **HumanEvalFix Python pass@1:** 18.3%
- **Training config:** `applications/methods/pcc/configs/cleanval.json`
- **Notes:** Resumed from checkpoint-700 of the original procedure. The only
  difference from the original run is the validation-split iid axis used for
  checkpoint selection.

## Download

```bash
python applications/data_prep/download_checkpoint.py --procedure original
python applications/data_prep/download_checkpoint.py --procedure cleanval
```

## Attribution

Checkpoints derive from the PCC architecture by Xnhyacinth et al.
(https://github.com/Xnhyacinth/PCC, MIT License). The compressor
(GPT-2-large), converter (~22M parameters), and decoder (Llama-3-8B-Instruct)
weights are loaded from their respective HF Hub releases.
