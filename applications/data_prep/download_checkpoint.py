"""Download a released PCC checkpoint from Hugging Face Hub.

Two checkpoints are released:
  - ``original``  : Stage-2 SFT with row-shuffled validation (checkpoint-3100,
                    15.2% on HumanEvalFix Python).
  - ``cleanval``  : Stage-2 SFT with problem-id-disjoint validation (checkpoint-2900,
                    18.3% on HumanEvalFix Python).

Usage
-----
::

    python applications/data_prep/download_checkpoint.py --procedure original
    python applications/data_prep/download_checkpoint.py --procedure cleanval
"""

from __future__ import annotations

import argparse
from pathlib import Path

_HUB_URLS = {
    "original": Path("checkpoints/HF_HUB_URL_ORIGINAL.txt"),
    "cleanval": Path("checkpoints/HF_HUB_URL_CLEANVAL.txt"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a PCC checkpoint from HF Hub.")
    parser.add_argument(
        "--procedure",
        choices=["original", "cleanval"],
        required=True,
        help="Which checkpoint to download.",
    )
    parser.add_argument(
        "--local_dir",
        default=None,
        help="Local directory to download into. Defaults to checkpoints/<procedure>/.",
    )
    args = parser.parse_args()

    url_file = _HUB_URLS[args.procedure]
    repo_id = url_file.read_text().strip().split("huggingface.co/")[-1]
    local_dir = args.local_dir or f"checkpoints/{args.procedure}"

    print(f"Downloading {repo_id} → {local_dir}/", flush=True)

    import subprocess
    cmd = ["huggingface-cli", "download", repo_id, "--local-dir", local_dir]
    result = subprocess.run(cmd, check=True)
    print(f"Done. Checkpoint at: {local_dir}/", flush=True)


if __name__ == "__main__":
    main()
