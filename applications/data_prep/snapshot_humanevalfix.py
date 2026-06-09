"""Snapshot HumanEvalFix Python to a local JSONL file.

Downloads the ``bigcode/humanevalpack`` Python subset from Hugging Face Hub
and writes it to ``data/humanevalfix_python/problems.jsonl``.

The snapshot date is recorded in ``data/humanevalfix_python/SOURCE.md``.

Usage
-----
::

    python applications/data_prep/snapshot_humanevalfix.py
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path


def main() -> None:
    from datasets import load_dataset

    out_dir = Path("data/humanevalfix_python")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading bigcode/humanevalpack (python)...", flush=True)
    ds = load_dataset("bigcode/humanevalpack", "python", split="test")
    rows = list(ds)
    print(f"  {len(rows)} samples", flush=True)

    out_path = out_dir / "problems.jsonl"
    with open(out_path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"  Wrote {out_path}", flush=True)

    today = date.today().isoformat()
    source_md = out_dir / "SOURCE.md"
    source_md.write_text(
        f"# HumanEvalFix Python — data provenance\n\n"
        f"- **Source:** `bigcode/humanevalpack` (Python subset, `test` split)\n"
        f"- **Snapshot date:** {today}\n"
        f"- **N samples:** {len(rows)}\n"
        f"- **Script:** `applications/data_prep/snapshot_humanevalfix.py`\n"
        f"- **License:** MIT (upstream HumanEvalPack license)\n"
    )


if __name__ == "__main__":
    main()
