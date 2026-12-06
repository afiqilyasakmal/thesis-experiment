"""
cek_extra.py
============
Gerbang 1 untuk model EXTRA (Eksperimen 3 tambahan): cek TOKENIZER saja,
tanpa GPU. Mirip cek_tokenizer_structured.py, tapi untuk model-model baru
di folder extra/ supaya daftar model utama (config.MODEL_LIST) tidak tersentuh.

Untuk tiap model EXTRA_MODELS, skrip ini:
    1. memuat tokenizer (AutoTokenizer),
    2. men-tokenisasi keempat output valid ({"label":"..."}) DALAM konteks prompt,
    3. memastikan bisa di-decode balik dengan benar (dasar constrained decoding),
    4. mencetak deretan token + max_new_tokens otomatis.

Kalau ada model yang GAGAL di sini (mis. tokenizer non-standar), model itu tidak
bisa dipakai untuk constrained decoding tanpa adaptasi tambahan.

Cara pakai (dari folder experiment/):
    HF_TOKEN=hf_xxx python extra/cek_extra.py
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from transformers import AutoTokenizer  # noqa: E402

from llm_inference.constrained import TokenTrie, candidate_token_ids  # noqa: E402
from llm_inference.schema import CANDIDATE_OUTPUTS  # noqa: E402

# "repo HF -> slug nama file". Hati-hati: pastikan repo persis (cek di halaman HF).
EXTRA_MODELS = [
    ("Qwen/Qwen3.5-9B", "qwen3.5-9b"),
    ("mistralai/Ministral-3-8B-Instruct-2512", "ministral-3-8b"),
    ("aisingapore/Qwen-SEA-LION-v5-9B", "sea-lion-v5-9b"),
]

# Prompt pendek yang dipakai sebagai KONTEKS tokenisasi (cukup untuk menguji
# apakah kandidat JSON ter-tokenisasi & ter-decode dengan benar).
_PROMPT = (
    "Tugas: Diberikan sebuah teks, tentukan apakah teks tersebut mengandung "
    "pornografi atau prostitusi.\nTeks: contoh singkat.\n"
    "Jawaban hanya berupa JSON dengan format {\"label\":\"<label>\"}."
)


def main():
    hf_token = os.environ.get("HF_TOKEN") or None
    semua_ok = True

    for model_name, slug in EXTRA_MODELS:
        print("\n" + "=" * 70)
        print(f"{model_name}  (slug: {slug})")
        print("=" * 70)
        try:
            tok = AutoTokenizer.from_pretrained(model_name, token=hf_token)
            print(f"eos_token={tok.eos_token!r} (id={tok.eos_token_id})")
            if tok.eos_token_id is None:
                raise ValueError("tokenizer tidak punya eos_token_id")

            prompt_ids = tok([_PROMPT], return_tensors=None)["input_ids"][0]
            seqs, methods = candidate_token_ids(tok, _PROMPT, prompt_ids, CANDIDATE_OUTPUTS)
            trie = TokenTrie(seqs)

            for cand, seq in zip(CANDIDATE_OUTPUTS, seqs):
                pieces = [tok.decode([t]) for t in seq]
                print(f"  {cand:38s} -> {len(seq):2d} token {pieces}")
            print(f"  max_new_tokens otomatis = {trie.max_len + 1}")
            print(f"  metode tokenisasi: {sorted(set(methods))} -> OK")
        except Exception as e:  # noqa: BLE001
            semua_ok = False
            print(f"  !! GAGAL: {type(e).__name__}: {e}")

    print("\n" + "=" * 70)
    print("HASIL:", "SEMUA OK" if semua_ok else "ADA YANG GAGAL (lihat detail di atas)")
    sys.exit(0 if semua_ok else 1)


if __name__ == "__main__":
    main()
