"""
cek_tokenizer_structured.py
===========================
Pengecekan CEPAT (tanpa GPU, hanya tokenizer) sebelum menjalankan Eksperimen 3.

Untuk setiap model di config.MODEL_LIST, skrip ini:
    1. memuat TOKENIZER saja (tidak memuat bobot model -> cepat, tanpa GPU),
    2. membangun prompt structured asli dari data uji (zero-shot & few-shot),
    3. memastikan keempat output valid ({"label":"..."}) bisa di-tokenisasi dan
       di-decode kembali dengan benar (dasar constrained decoding),
    4. mencetak deretan token tiap label + panjang maksimum (= max_new_tokens - 1).

Cara pakai (dari folder experiment/):
    HF_TOKEN=hf_xxx python cek_tokenizer_structured.py
"""

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from transformers import AutoTokenizer  # noqa: E402

from config import MODEL_LIST  # noqa: E402
from llm_inference.constrained import TokenTrie, candidate_token_ids  # noqa: E402
from llm_inference.io_utils import read_input  # noqa: E402
from llm_inference.prompts import (  # noqa: E402
    build_few_shot_prompt_structured,
    build_zero_shot_prompt_structured,
)
from llm_inference.schema import CANDIDATE_OUTPUTS  # noqa: E402


def contoh_prompt():
    """Ambil beberapa prompt structured asli dari dataset (few-shot bila file contoh ada)."""
    prompts = []
    test = read_input("dataset/test.csv")[:3]
    for r in test:
        prompts.append(("zero", build_zero_shot_prompt_structured([r["idx"], r["text"], r["label"]])))
    if os.path.exists("dataset/test_with_example.jsonl"):
        few = read_input("dataset/test_with_example.jsonl")[:3]
        for r in few:
            prompts.append(("few", build_few_shot_prompt_structured(
                [r["idx"], r["text"], r["label"]], r["examples"], 5)))
    return prompts


def main():
    hf_token = os.environ.get("HF_TOKEN") or None
    prompts = contoh_prompt()
    semua_ok = True
    for model_name in MODEL_LIST:
        print("\n" + "=" * 70)
        print(model_name)
        print("=" * 70)
        try:
            tok = AutoTokenizer.from_pretrained(model_name, token=hf_token)
            print(f"eos_token={tok.eos_token!r} (id={tok.eos_token_id})")
            if tok.eos_token_id is None:
                raise ValueError("tokenizer tidak punya eos_token_id")
            metode_semua = set()
            for i, (ptype, prompt) in enumerate(prompts):
                prompt_ids = tok([prompt], return_tensors=None)["input_ids"][0]
                seqs, methods = candidate_token_ids(tok, prompt, prompt_ids, CANDIDATE_OUTPUTS)
                trie = TokenTrie(seqs)
                metode_semua.update(methods)
                if i == 0:
                    for cand, seq in zip(CANDIDATE_OUTPUTS, seqs):
                        pieces = [tok.decode([t]) for t in seq]
                        print(f"  {cand:38s} -> {len(seq):2d} token {pieces}")
                    print(f"  max_new_tokens otomatis = {trie.max_len + 1}")
            print(f"  metode tokenisasi: {sorted(metode_semua)} pada {len(prompts)} prompt  -> OK")
        except Exception as e:  # lanjut ke model berikutnya, tapi tandai gagal
            semua_ok = False
            print(f"  !! GAGAL: {type(e).__name__}: {e}")
    print("\nHASIL:", "SEMUA OK" if semua_ok else "ADA YANG GAGAL (lihat di atas)")
    sys.exit(0 if semua_ok else 1)


if __name__ == "__main__":
    main()
