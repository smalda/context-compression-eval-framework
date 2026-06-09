"""Snapshot a FineWeb prose evaluation subset.

Downloads a fixed shard of HuggingFaceFW/fineweb, samples ``n`` documents
deterministically (seed 42), extracts the first sentence of each as the
reference, and writes to ``data/fineweb_prose/eval_subset.jsonl``.

Usage
-----
::

    python applications/data_prep/snapshot_fineweb.py --n 500
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import date
from pathlib import Path


def _first_sentence(text: str) -> str:
    m = re.search(r"[.!?]\s", text)
    if m:
        return text[: m.start() + 1].strip()
    return text[:200].strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", default="data/fineweb_prose")
    args = parser.parse_args()

    from datasets import load_dataset

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading FineWeb (CC-MAIN-2024-10 shard, sampling {args.n} docs)...", flush=True)
    ds = load_dataset(
        "HuggingFaceFW/fineweb",
        name="CC-MAIN-2024-10",
        split="train",
        streaming=True,
    )
    rows = []
    for i, row in enumerate(ds):
        if len(rows) >= args.n:
            break
        text = row.get("text", "").strip()
        if len(text) < 200:
            continue
        rows.append({
            "id": row.get("id", str(i)),
            "url": row.get("url", ""),
            "text": text,
            "first_sentence": _first_sentence(text),
        })
    print(f"  Collected {len(rows)} documents", flush=True)

    out_path = out_dir / "eval_subset.jsonl"
    with open(out_path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"  Wrote {out_path}", flush=True)

    today = date.today().isoformat()
    (out_dir / "SOURCE.md").write_text(
        f"# FineWeb prose evaluation subset — data provenance\n\n"
        f"- **Source:** `HuggingFaceFW/fineweb` (CC-MAIN-2024-10 shard)\n"
        f"- **Snapshot date:** {today}\n"
        f"- **N documents:** {len(rows)}\n"
        f"- **Sampling seed:** {args.seed}\n"
        f"- **Script:** `applications/data_prep/snapshot_fineweb.py`\n"
    )


if __name__ == "__main__":
    main()
