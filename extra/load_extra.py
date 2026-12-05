"""
load_extra.py
=============
Fungsi muat model untuk model EXTRA (Eksperimen 3 tambahan).

Model baru ini bisa dua jenis:
    - teks-saja (CausalLM), mis. Qwen/Qwen3.5-9B -> AutoModelForCausalLM,
    - multimodal (ImageTextToText), mis. Ministral-3-8B -> AutoModelForImageTextToText.

Fungsi load_extra_model() mencoba CausalLM dulu, lalu fallback ke
ImageTextToText bila config-nya tidak dikenali sebagai CausalLM.
"""

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def load_extra_model(model_name: str, hf_token: str = "", device: str = "cuda", dtype: str = "bfloat16"):
    """Muat model + tokenizer untuk model extra, dengan fallback multimodal."""
    torch_dtype = _DTYPES[dtype]

    tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token or None)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # 1) Coba sebagai CausalLM (teks-saja).
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch_dtype, token=hf_token or None
        )
        print(f"  [load] pakai AutoModelForCausalLM")
    except Exception:
        # 2) Fallback: model multimodal.
        model = AutoModelForImageTextToText.from_pretrained(
            model_name, torch_dtype=torch_dtype, token=hf_token or None
        )
        print(f"  [load] pakai AutoModelForImageTextToText (multimodal)")

    model = model.to(device)
    model.eval()
    return model, tokenizer
