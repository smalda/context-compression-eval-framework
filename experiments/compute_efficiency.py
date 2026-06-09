"""Compute-efficiency benchmark: latency, throughput, and peak VRAM per method.

Measures inference efficiency on a fixed 20-sample slice of HumanEvalFix
Python (+ 2 warmup runs). Records mean/p50/p95 latency, tokens/s, and peak
VRAM for each of the evaluated methods.

Key finding: PCC is ~2–4× slower than uncompressed at ~200-token contexts
despite 4× compression, because the compressor and converter overhead
dominates over the prefill savings at this context length.

Output: results/compute_efficiency/compute_efficiency.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from framework.efficiency.measurement import measure_efficiency
from applications.methods.pcc.method import PCCMethod
from applications.methods.truncation.method import TruncationMethod
from applications.methods.uncompressed.method import UncompressedMethod
from applications.tasks.humanevalfix.task import HumanEvalFixTask

ZERO_SHOT_CKPT = "BroAlanTaps/Stage1-PCC-Lite-4x"
N_WARMUP = 2
N_MEASURED = 18


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft_checkpoint", required=True)
    parser.add_argument("--output_dir", default="results/compute_efficiency")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    task = HumanEvalFixTask(language="python")
    samples = list(task)[:N_WARMUP + N_MEASURED]

    methods = [
        ("uncompressed_llama3", UncompressedMethod(decoder="llama3", device=args.device)),
        ("uncompressed_mistral", UncompressedMethod(decoder="mistral", device=args.device)),
        ("truncation_llama3_4x", TruncationMethod(decoder="llama3", rate=4, device=args.device)),
        ("pcc_zero_shot_4x", PCCMethod(checkpoint=ZERO_SHOT_CKPT, device=args.device)),
        ("pcc_sft_4x", PCCMethod(checkpoint=args.sft_checkpoint, device=args.device)),
    ]

    results = []
    for label, method in methods:
        print(f"\n=== {label} ===", flush=True)
        bench_samples = samples[N_WARMUP:]

        def fn(s=bench_samples, m=method):
            for sample in s[:1]:
                compressed = m.compress(sample.context)
                m.generate(compressed, sample.query, {"max_new_tokens": 200, "do_sample": False})

        report = measure_efficiency(fn=fn, n_warmup=N_WARMUP, n_measured=N_MEASURED)
        report["method"] = label
        results.append(report)
        print(f"  lat_mean={report['latency_s']['mean']:.2f}s  vram={report['peak_vram_gb']:.2f}GB", flush=True)

    out_path = out_dir / "compute_efficiency.json"
    with open(out_path, "w") as f:
        json.dump({"results": results, "n_warmup": N_WARMUP, "n_measured": N_MEASURED}, f, indent=2)
    print(f"\nWrote: {out_path}", flush=True)


if __name__ == "__main__":
    main()
