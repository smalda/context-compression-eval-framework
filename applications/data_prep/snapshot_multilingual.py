"""Snapshot multilingual HumanEvalFix to local JSONL files.

Downloads all five language subsets of ``bigcode/humanevalpack`` and writes
them to ``data/multilingual_humanevalfix/{python,js,java,go,cpp}/problems.jsonl``.

Usage
-----
::

    python applications/data_prep/snapshot_multilingual.py
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

LANGUAGES = {
    "python": "python",
    "js": "js",
    "java": "java",
    "go": "go",
    "cpp": "cpp",
}


def main() -> None:
    from datasets import load_dataset

    today = date.today().isoformat()
    base_dir = Path("data/multilingual_humanevalfix")

    for lang_dir, hf_subset in LANGUAGES.items():
        out_dir = base_dir / lang_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"Loading bigcode/humanevalpack ({hf_subset})...", flush=True)
        ds = load_dataset("bigcode/humanevalpack", hf_subset, split="test")
        rows = list(ds)
        out_path = out_dir / "problems.jsonl"
        with open(out_path, "w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        (out_dir / "SOURCE.md").write_text(
            f"# HumanEvalFix {lang_dir} — data provenance\n\n"
            f"- **Source:** `bigcode/humanevalpack` (`{hf_subset}` subset, `test` split)\n"
            f"- **Snapshot date:** {today}\n"
            f"- **N samples:** {len(rows)}\n"
            f"- **Script:** `applications/data_prep/snapshot_multilingual.py`\n"
        )
        print(f"  Wrote {out_path} ({len(rows)} samples)", flush=True)


if __name__ == "__main__":
    main()
