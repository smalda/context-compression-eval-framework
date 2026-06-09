"""PCC (Prefix-level Context Compression) method implementation.

Wraps the upstream PCC model (GPT-2-large compressor + linear converter +
frozen Llama-3-8B-Instruct decoder) as a ``CompressionMethod``.

Architecture summary
--------------------
- Compressor: GPT-2-large (774M parameters), produces hidden-state segments.
- Converter: ~22M linear projection from GPT-2 hidden size to Llama-3 hidden size.
- Decoder: frozen Llama-3-8B-Instruct.
- Segment length: 256 GPT-2 tokens → ``segment_length / rate`` memory slots.
- Stage-1 checkpoint: reconstruction pretrain on FineWeb (BroAlanTaps/Stage1-PCC-Lite-4x).
- Stage-2 checkpoints: SFT on RunBugRun 50K — two procedures differing in
  validation-split iid axis (see ``applications/methods/pcc/configs/``).

Usage
-----
::

    from applications.methods.pcc.method import PCCMethod

    method = PCCMethod(checkpoint="BroAlanTaps/Stage1-PCC-Lite-4x", rate=4)
    compressed = method.compress(buggy_code)
    output, telemetry = method.generate(compressed, prompt, gen_kwargs)
"""

from __future__ import annotations

import math
import time
from pathlib import Path

from framework.core.method import CompressionMethod, CompressedContext

SEGMENT_LENGTH = 256
DEFAULT_DECODER = "NousResearch/Meta-Llama-3-8B-Instruct"
DEFAULT_RATE = 4


class PCCMethod(CompressionMethod):
    """Wraps PCC inference as a ``CompressionMethod``.

    Parameters
    ----------
    checkpoint:
        HF Hub model ID or local path to the PCC checkpoint. For the zero-shot
        condition use ``"BroAlanTaps/Stage1-PCC-Lite-4x"``; for the SFT
        condition pass the local checkpoint directory.
    rate:
        Compression rate (default 4 → ``segment_length / rate`` memory slots
        per segment).
    device:
        PyTorch device string (e.g. ``"cuda"``).
    """

    name = "pcc"

    def __init__(
        self,
        checkpoint: str,
        rate: int = DEFAULT_RATE,
        device: str = "cuda",
    ) -> None:
        import os
        import sys

        self.checkpoint = checkpoint
        self.rate = rate
        self.device = device
        self._embed_len = SEGMENT_LENGTH // rate
        self._model = None
        self._tok = None
        self.name = f"pcc_{Path(checkpoint).name if Path(checkpoint).exists() else checkpoint.split('/')[-1]}"

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from model.model import PCC
        from experience.dataclass import Config

        config = Config(
            device=self.device,
            dataset="",
            compress_model=self.checkpoint,
            converter_model=self.checkpoint,
            decoder_model=DEFAULT_DECODER,
            embed_len=self._embed_len,
            write=False,
            segment_length=SEGMENT_LENGTH,
            use_lora=False,
        )
        self._model = PCC(config).to(self.device).eval()
        self._tok = self._model.compressor.tokenizer

    def compress(self, context: str) -> CompressedContext:
        self._load()
        ids = self._tok(context, return_tensors=None)["input_ids"]
        n_segments = math.ceil(len(ids) / SEGMENT_LENGTH)
        return CompressedContext(
            payload=ids,
            meta={
                "input_tokens": len(ids),
                "compressed_tokens": n_segments * self._embed_len,
                "n_segments": n_segments,
                "compression_ratio": self.rate,
                "checkpoint": self.checkpoint,
            },
        )

    def generate(
        self,
        compressed: CompressedContext,
        query: str,
        gen_kwargs: dict,
    ) -> tuple[str, dict]:
        self._load()
        import torch

        ids = compressed.payload
        max_new_tokens = gen_kwargs.get("max_new_tokens", 512)

        t0 = time.perf_counter()
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                output_text = self._model.generate(
                    ids, query, max_new_token=max_new_tokens
                )
        latency = time.perf_counter() - t0

        return output_text, {"generate_latency_s": latency}

    def declared_strata(self) -> list[str]:
        return ["compression_ratio", "n_segments"]
