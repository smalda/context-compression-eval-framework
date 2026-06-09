"""Uncompressed (no-op) baseline.

Passes the full context to the decoder without any compression. ``compress``
is a no-op that returns the context as a plain-string payload.

Used as:
  - The upper-bound reference point for all compression methods.
  - The denominator for computing relative capability loss.
  - The contamination-probe baseline (Llama-3: 45.1%, Mistral: 43.3%).

Both Llama-3 and Mistral decoders are supported.
"""

from __future__ import annotations

import time

from framework.core.method import CompressionMethod, CompressedContext

LLAMA3 = "NousResearch/Meta-Llama-3-8B-Instruct"
MISTRAL = "mistralai/Mistral-7B-Instruct-v0.2"


class UncompressedMethod(CompressionMethod):
    """No-op compression: passes the full context to the decoder.

    Parameters
    ----------
    decoder:
        HF Hub model ID. Use ``"llama3"`` or ``"mistral"`` as shortcuts.
    device:
        PyTorch device string.
    """

    def __init__(self, decoder: str = "llama3", device: str = "cuda") -> None:
        if decoder == "llama3":
            decoder = LLAMA3
        elif decoder == "mistral":
            decoder = MISTRAL
        self._decoder_id = decoder
        self.device = device
        self._tok = None
        self._model = None
        self.name = f"uncompressed_{decoder.split('/')[-1].lower()}"

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(self._decoder_id)
        self._model = AutoModelForCausalLM.from_pretrained(
            self._decoder_id, torch_dtype=torch.bfloat16, device_map=self.device
        ).eval()

    def compress(self, context: str) -> CompressedContext:
        self._load()
        ids = self._tok(context, return_tensors=None)["input_ids"]
        return CompressedContext(
            payload=context,
            meta={
                "input_tokens": len(ids),
                "compressed_tokens": len(ids),
                "compression_ratio": 1.0,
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

        context = compressed.payload
        max_new_tokens = gen_kwargs.get("max_new_tokens", 400)

        if "llama" in self._decoder_id.lower():
            prompt_text = (
                "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
                f"{query}\n\n```python\n{context}\n```\n"
                "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n```python\n"
            )
        else:
            prompt_text = (
                f"<s>[INST] {query} [/INST] ```python\n{context}"
            )

        input_ids = self._tok(prompt_text, return_tensors="pt").input_ids.to(self.device)

        t0 = time.perf_counter()
        with torch.no_grad():
            out = self._model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=gen_kwargs.get("do_sample", False),
                pad_token_id=self._tok.eos_token_id,
            )
        latency = time.perf_counter() - t0

        new_ids = out[0, input_ids.shape[1]:]
        output_text = self._tok.decode(new_ids, skip_special_tokens=True)

        return output_text, {
            "generate_latency_s": latency,
            "new_tokens": new_ids.shape[0],
            "prompt_tokens": input_ids.shape[1],
        }

    def declared_strata(self) -> list[str]:
        return ["compression_ratio"]
