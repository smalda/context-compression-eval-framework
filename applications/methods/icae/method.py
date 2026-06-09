"""ICAE (In-Context Autoencoder) method implementation.

Wraps ICAE-v2 (LoRA Mistral-7B-Instruct-v0.2, 4× compression, 128 memory
slots) as a ``CompressionMethod``.

Architecture summary
--------------------
- Base model: Mistral-7B-Instruct-v0.2.
- LoRA rank 512, alpha 32.
- Memory size: 128 slots (``MEM_SIZE``), compression rate ~4× for typical inputs.
- Weights loaded from Hugging Face Hub at first call.

Reference: Ge et al. (2024), "In-Context Autoencoder for Context Compression
in a Large Language Model."

Usage
-----
::

    from applications.methods.icae.method import ICAEMethod

    method = ICAEMethod()
    compressed = method.compress(context_text)
    output, telemetry = method.generate(compressed, instruction, gen_kwargs)
"""

from __future__ import annotations

import time

from framework.core.method import CompressionMethod, CompressedContext

ICAE_HF_REPO = "princeton-nlp/ICAE"
BASE_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
MEM_SIZE = 128
LORA_R = 512
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
MEAN_COMPRESSION_RATE = 4
MAX_INPUT_LEN = 5120


class ICAEMethod(CompressionMethod):
    """Wraps ICAE-v2 inference as a ``CompressionMethod``.

    Parameters
    ----------
    device:
        PyTorch device string (e.g. ``"cuda"``).
    """

    name = "icae_zero_shot"

    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        import torch.nn as nn
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import get_peft_model, LoraConfig
        from safetensors.torch import load_file
        from huggingface_hub import hf_hub_download

        class _ICAE(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.icae = AutoModelForCausalLM.from_pretrained(
                    BASE_MODEL, torch_dtype=torch.bfloat16
                )
                self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
                vocab_size = self.icae.config.vocab_size + 1
                self.pad_token_id = vocab_size - 1
                self.mem_size = MEM_SIZE
                vocab_size_with_mem = vocab_size + MEM_SIZE
                self.ae_token_id = vocab_size_with_mem
                self.lm_token_id = vocab_size_with_mem + 1
                self.ft_token_id = vocab_size_with_mem + 2
                self.icae.resize_token_embeddings(vocab_size_with_mem + 3)
                self.bos_id = 1
                self.eos_id = 2
                self.dim = self.icae.config.hidden_size
                lora_config = LoraConfig(
                    r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                    bias="none", task_type="CAUSAL_LM",
                )
                self.icae = get_peft_model(self.icae, lora_config)

            def encode(self, input_ids):
                mem_tokens = torch.arange(
                    self.ae_token_id, self.ae_token_id + self.mem_size,
                    device=input_ids.device
                ).unsqueeze(0).expand(input_ids.size(0), -1)
                ae_input = torch.cat([input_ids, mem_tokens], dim=1)
                with torch.no_grad():
                    outputs = self.icae(input_ids=ae_input, output_hidden_states=True)
                memory = outputs.hidden_states[-1][:, -self.mem_size:, :]
                return memory

            def decode(self, memory, prompt_ids, max_new_tokens=400):
                import torch
                lm_prefix = torch.tensor(
                    [[self.lm_token_id]], dtype=torch.long, device=memory.device
                )
                lm_embeds = self.icae.get_input_embeddings()(lm_prefix)
                prompt_embeds = self.icae.get_input_embeddings()(prompt_ids)
                inputs_embeds = torch.cat([memory, lm_embeds, prompt_embeds], dim=1)
                with torch.no_grad():
                    out_ids = self.icae.generate(
                        inputs_embeds=inputs_embeds,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                    )
                return out_ids

        model = _ICAE()
        weights_path = hf_hub_download(repo_id=ICAE_HF_REPO, filename="icae_v2.safetensors")
        state_dict = load_file(weights_path)
        model.load_state_dict(state_dict, strict=False)
        model = model.to(self.device).eval()
        self._model = model

    def compress(self, context: str) -> CompressedContext:
        self._load()
        import torch

        tok = self._model.tokenizer
        ids = tok(
            context, return_tensors="pt", truncation=True, max_length=MAX_INPUT_LEN
        ).input_ids.to(self.device)

        memory = self._model.encode(ids)

        return CompressedContext(
            payload=memory,
            meta={
                "input_tokens": ids.shape[1],
                "compressed_tokens": MEM_SIZE,
                "compression_ratio": max(1.0, ids.shape[1] / MEM_SIZE),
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

        tok = self._model.tokenizer
        memory = compressed.payload
        max_new_tokens = gen_kwargs.get("max_new_tokens", 400)

        prompt_ids = tok(query, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)

        t0 = time.perf_counter()
        out_ids = self._model.decode(memory, prompt_ids, max_new_tokens=max_new_tokens)
        latency = time.perf_counter() - t0

        new_tokens = out_ids[0, -(out_ids.shape[1] - (memory.shape[1] + 1 + prompt_ids.shape[1])):]
        output_text = tok.decode(new_tokens, skip_special_tokens=True)

        return output_text, {"generate_latency_s": latency}

    def declared_strata(self) -> list[str]:
        return ["compression_ratio"]
