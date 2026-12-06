"""
no_thinking.py
==============
Matikan thinking mode model Qwen-family (Qwen3.5-9B, SEA-LION v5) pada mode
FREE dengan memblokir token thinking (<think>, <|reasoning|>, dst.) lewat
LogitsProcessor — TANPA mengubah format prompt (tetap raw prompt).

Model yang tidak punya token thinking (mis. Ministral-3-8B) otomatis tidak
terpengaruh: daftar token yang diblokir kosong, sehingga generate_answer_no_think
sama saja dengan generate_answer biasa.
"""

import torch
from transformers import LogitsProcessor, LogitsProcessorList

# Kandidat token penanda "thinking" pada model Qwen3-family.
_THINK_TOKENS = [
    "<think>", "</think>",
    "<|reasoning|>", "</|reasoning|>",
    "<|begin_of_thought|>", "<|end_of_thought|>",
]


class NoThinkingLogitsProcessor(LogitsProcessor):
    """Blokir token thinking (skor = -inf) pada setiap langkah decode."""

    def __init__(self, blocked_ids):
        self.blocked_ids = list(blocked_ids)

    def __call__(self, input_ids, scores):
        for tid in self.blocked_ids:
            scores[:, tid] = float("-inf")
        return scores


def collect_blocked_ids(tokenizer):
    """Kumpulkan id token thinking yang benar-benar ADA di vocab tokenizer ini."""
    unk = getattr(tokenizer, "unk_token_id", None)
    ids = set()
    for tok in _THINK_TOKENS:
        tid = tokenizer.convert_tokens_to_ids(tok)
        if tid is not None and tid != unk:
            ids.add(tid)
    return sorted(ids)


def generate_answer_no_think(prompt, tokenizer, model, device,
                             max_new_tokens=15, blocked_ids=None):
    """Generasi bebas (greedy) dengan token thinking diblokir."""
    if blocked_ids is None:
        blocked_ids = collect_blocked_ids(tokenizer)
    processors = LogitsProcessorList([NoThinkingLogitsProcessor(blocked_ids)]) if blocked_ids else None

    inputs = tokenizer([prompt], return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            logits_processor=processors,
            return_dict_in_generate=True,
            output_scores=True,
        )

    input_length = inputs.input_ids.shape[1]
    generated = outputs.sequences[:, input_length:]
    return tokenizer.batch_decode(generated)[0]
