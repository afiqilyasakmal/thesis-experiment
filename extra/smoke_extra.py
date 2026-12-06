"""
smoke_extra.py
==============
Gerbang 2 untuk model EXTRA (Eksperimen 3 tambahan): memuat model + tokenizer,
lalu generate SATU jawaban STRUCTURED (constrained decoding) untuk memastikan
model bisa dimuat ke GPU dan dipakai dengan logits_processor.

Cara pakai (di dalam container, venv .env-extra):
    HF_TOKEN=hf_xxx python extra/smoke_extra.py
"""

import gc
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402

from extra.load_extra import load_extra_model  # noqa: E402
from llm_inference.model_utils import generate_answer_structured  # noqa: E402
from llm_inference.schema import parse_output  # noqa: E402

# "repo HF -> slug nama file". Samakan dengan extra/cek_extra.py.
EXTRA_MODELS = [
    ("Qwen/Qwen3.5-9B", "qwen3.5-9b"),
    ("mistralai/Ministral-3-8B-Instruct-2512", "ministral-3-8b"),
    ("aisingapore/Qwen-SEA-LION-v5-9B", "sea-lion-v5-9b"),
]

_PROMPT = (
    "Tugas: Diberikan sebuah teks, tentukan apakah teks tersebut mengandung "
    "pornografi atau prostitusi.\nTeks: siang begini kalau sange cuma bisa nonton.\n"
    "Jawaban hanya berupa JSON dengan format {\"label\":\"<label>\"}."
)


def main():
    hf_token = os.environ.get("HF_TOKEN", "")
    device = "cuda"
    semua_ok = True

    for model_name, slug in EXTRA_MODELS:
        print("\n" + "=" * 70)
        print(f"{model_name}  (slug: {slug})")
        print("=" * 70)
        model = tokenizer = None
        try:
            model, tokenizer = load_extra_model(model_name, hf_token, device, "bfloat16")
            answer = generate_answer_structured(_PROMPT, tokenizer, model, device)
            parsed = parse_output(answer)
            ok = parsed is not None
            semua_ok = semua_ok and ok
            print(f"  jawaban : {answer!r}")
            print(f"  valid   : {'YA' if ok else 'TIDAK'} (label={parsed.label if parsed else None})")
        except Exception as e:  # noqa: BLE001
            semua_ok = False
            print(f"  !! GAGAL: {type(e).__name__}: {e}")
        finally:
            del model, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print("\n" + "=" * 70)
    print("HASIL:", "SEMUA OK" if semua_ok else "ADA YANG GAGAL (lihat detail di atas)")
    sys.exit(0 if semua_ok else 1)


if __name__ == "__main__":
    main()
