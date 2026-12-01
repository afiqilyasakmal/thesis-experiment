"""
inference.py
============
Mengatur proses INFERENSI MASSAL (bulk): membaca file JSONL input, membangun prompt
untuk setiap baris data, menjalankan model, lalu menulis hasilnya ke file output.

File ini adalah "inti" dari TAHAP 1. Ia tidak dipanggil langsung oleh pengguna,
melainkan dipanggil oleh main.py (entry point). Pemisahan ini membuat alur lebih
mudah dibaca dan diuji.
"""

import json
import os
import time

from llm_inference.io_utils import read_input
from llm_inference.model_utils import (
    generate_answer,
    generate_answer_structured,
    load_model_tokenizer,
)
from llm_inference.prompts import (
    build_few_shot_prompt,
    build_few_shot_prompt_structured,
    build_zero_shot_prompt,
    build_zero_shot_prompt_structured,
)
from llm_inference.schema import parse_output
from trace import trace_input, trace_output, trace_running, trace_start


def _build_prompt(record: dict, prompt_type: str, num_examples: int, output_mode: str = "free") -> str:
    """
    Membangun prompt untuk satu record data berdasarkan tipe prompt.

    Argumen:
        record       : satu dict hasil parsing JSONL (berisi "text", "label", "examples").
        prompt_type  : "zero" (zero-shot) atau "few" (few-shot).
        num_examples : jumlah contoh per label (hanya dipakai saat few-shot).
        output_mode  : "free" (Eksperimen 1 & 2, teks bebas) atau
                       "structured" (Eksperimen 3, JSON Pydantic + constrained decoding).
    """
    # list_inference_input mengikuti konvensi reference/: [0]=idx, [1]=text, [2]=label.
    list_inference_input = [record.get("idx"), record["text"], record.get("label")]

    structured = output_mode == "structured"
    if prompt_type == "zero":
        builder = build_zero_shot_prompt_structured if structured else build_zero_shot_prompt
        return builder(list_inference_input)
    elif prompt_type == "few":
        # record["examples"] berisi contoh-contoh few-shot dari tahap get_example.
        builder = build_few_shot_prompt_structured if structured else build_few_shot_prompt
        return builder(list_inference_input, record.get("examples", {}), num_examples)
    else:
        raise ValueError(f"prompt_type tidak dikenal: {prompt_type!r} (pilih 'zero' atau 'few')")


def run_bulk_inference(
    input_file_path: str,
    output_file_path: str,
    prompt_type: str,
    num_examples: int,
    model_name: str,
    device: str,
    hf_token: str,
    dtype: str,
    quantize: str = None,
    max_new_tokens: int,
    return_scores: bool,
    verbose: bool,
    output_mode: str = "free",
    limit: int = 0,
) -> None:
    """
    Menjalankan inferensi untuk seluruh baris file JSONL dan menyimpan hasilnya.

    Alur di dalam fungsi ini:
        1. Muat model + tokenizer (sekali saja, di luar loop, agar efisien).
        2. Baca seluruh data JSONL.
        3. Untuk setiap baris: bangun prompt -> generate jawaban -> tulis hasilnya
           langsung ke file partial (inkremental). Bila proses terputus, record yang
           sudah selesai tidak hilang dan bisa dilanjutkan (resume) saat dijalankan ulang.
        4. Setelah seluruh baris selesai, pindahkan file partial menjadi file output.
    """
    # 0) Jejak langkah (trace): ringkasan tahap inferensi.
    trace_start("inference", "run_bulk_inference")
    trace_input(
        f"input={input_file_path}, prompt_type={prompt_type}, "
        f"model={model_name}, device={device}, dtype={dtype}, quantize={quantize}, "
        f"output_mode={output_mode}"
    )
    if output_mode not in ("free", "structured"):
        raise ValueError(f"output_mode tidak dikenal: {output_mode!r} (pilih 'free' atau 'structured')")

    # 1) Muat model & tokenizer satu kali untuk seluruh data.
    #    Banner ini SELALU dicetak (bukan hanya saat verbose) supaya di log terlihat
    #    jelas model & mode mana yang sedang dikerjakan.
    print(
        f"\n>>> LLM: {model_name} | MODE: {prompt_type}-shot | OUTPUT: {output_mode} | "
        f"DEVICE: {device} | max_new_tokens: "
        f"{'otomatis (constrained)' if output_mode == 'structured' else max_new_tokens}"
    )
    if verbose:
        print(f"Memuat model dan tokenizer: {model_name} (device={device}, dtype={dtype})")
    model, tokenizer = load_model_tokenizer(model_name, hf_token, device, dtype, quantize)

    # 2) Baca data JSONL.
    records = read_input(input_file_path)
    if limit and limit > 0:
        # Mode uji coba (smoke test): hanya proses N record pertama.
        records = records[:limit]
        print(f"[limit] hanya memproses {len(records)} record pertama (smoke test)")
    total = len(records)
    print(f"Total data yang akan diproses: {total}")

    # 3) Tentukan titik resume dari file partial (record yang sudah selesai di run
    #    sebelumnya). Hasil ditulis ke `output_file_path + ".part"` secara inkremental,
    #    lalu DI-RENAME menjadi file final hanya setelah seluruh record selesai.
    #    Dengan begitu, file final hanya ada bila run benar-benar tuntas, dan
    #    `step()` di run_experiment.sh tetap menganggap file setengah jadi sebagai
    #    "belum selesai" (bisa di-resume, bukan di-skip).
    part_path = output_file_path + ".part"
    start_idx = 0
    if os.path.exists(part_path):
        with open(part_path, "r", encoding="utf-8") as pf:
            start_idx = sum(1 for _ in pf)
        print(
            f"[resume] {start_idx}/{total} record sudah selesai; "
            f"lanjut dari record ke-{start_idx + 1}"
        )

    # 4) Loop inferensi per baris (mulai dari start_idx), tulis tiap record langsung.
    os.makedirs(os.path.dirname(part_path) or ".", exist_ok=True)
    part_f = open(part_path, "a", encoding="utf-8")
    start_time = time.time()
    try:
        for i in range(start_idx, total):
            record = records[i]
            prompt = _build_prompt(record, prompt_type, num_examples, output_mode)

            # Jejak contoh prompt (hanya record pertama yang diproses pada run ini).
            if i == start_idx:
                prompt_func = (
                    "build_zero_shot_prompt" if prompt_type == "zero"
                    else "build_few_shot_prompt"
                ) + ("_structured" if output_mode == "structured" else "")
                trace_start("prompts", prompt_func)
                trace_input(record["text"])
                trace_running()
                trace_output(prompt)

            try:
                if output_mode == "structured":
                    result = generate_answer_structured(
                        prompt, tokenizer, model, device, return_scores
                    )
                else:
                    result = generate_answer(
                        prompt, tokenizer, model, device, max_new_tokens, return_scores
                    )
                if return_scores:
                    answer, subtokens, scores = result
                    record["original_answer"] = answer
                    record["list_subtoken"] = subtokens
                    record["list_subtoken_score"] = scores
                else:
                    record["original_answer"] = result
                if output_mode == "structured":
                    # Validasi Pydantic langsung saat inferensi (dicek ulang di evaluate.py).
                    parsed = parse_output(record["original_answer"])
                    record["structured_label"] = parsed.label if parsed else None
            except Exception as e:
                # Jangan hentikan seluruh proses hanya karena satu baris gagal
                # (misal input terlalu panjang / OOM). Tandai dan lanjutkan.
                if verbose:
                    print(f"[GAGAL] baris ke-{i + 1}: {e}")
                record["original_answer"] = "failed_to_get_inference_result"

            # Tulis record yang sudah selesai ke file partial (inkremental + flush).
            part_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            part_f.flush()

            # Jejak contoh jawaban model (hanya record pertama yang diproses pada run ini).
            if i == start_idx:
                trace_start("model_utils", "generate_answer")
                trace_input(
                    f"prompt mentah (tanpa chat template), output_mode={output_mode}, "
                    f"greedy (do_sample=False)"
                )
                trace_running()
                trace_output(record["original_answer"])

            # Progres: selalu cetak tiap 100 record (atau record terakhir) supaya
            # terlihat LLM sedang memproses bagian mana; saat verbose, cetak tiap record.
            if verbose or (i + 1) % 100 == 0 or (i + 1) == total:
                elapsed = time.time() - start_time
                print(f"  [progres] {i + 1}/{total} record ({elapsed:.2f}s)")
    finally:
        part_f.close()

    # 5) Seluruh record selesai: pindahkan file partial menjadi file final.
    os.replace(part_path, output_file_path)
    print(f"Inferensi selesai. Hasil tersimpan di: {output_file_path}")

    # 5) Cetak 10 hasil pertama sebagai contoh ke terminal.
    print("\n" + "=" * 64)
    print("TOP 10 HASIL INFERENSI (10 record pertama)")
    print("=" * 64)
    for r in records[:10]:
        teks = (r.get("text") or "").replace("\n", " ")[:70]
        print(
            f"[{r.get('idx', '?')}] label={r.get('label', '-')} "
            f"| jawaban_model={r.get('original_answer', '-')}"
        )
        print(f"     teks: {teks}")
