"""
model_utils.py
==============
Fungsi untuk memuat model & tokenizer, serta menjalankan inferensi (generasi teks).

PERBEDAAN PENTING dengan folder reference/:
    - Kode reference/ didesain untuk Kaggle/Colab, sehingga memakai
      `device_map="auto"` dan `torch_dtype=bfloat16` secara hard-coded.
    - Kode ini didesain untuk dijalankan di SERVER (via SSH). Oleh karena itu,
      pemilihan device ("cuda", "cuda:0", "cpu") dan tipe data (dtype) dibuat
      EKSPLISIT dan dapat diatur lewat argumen CLI (lihat main.py).
      Pengecualian: bila terdeteksi >1 GPU CUDA, model dimuat dengan
      device_map="balanced" supaya bobot DIPAKSA ter-shard merata ke semua GPU
      (7B sekalipun; "auto" menaruh 7B di 1 GPU saja -> OOM saat prompt few-shot panjang).
"""

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

from llm_inference.constrained import TokenTrie, allowed_token_ids, candidate_token_ids
from llm_inference.schema import CANDIDATE_OUTPUTS
from trace import trace_input, trace_output, trace_running, trace_start


def load_model_tokenizer(
    model_name: str,
    hf_token: str = "",
    device: str = "cuda",
    dtype: str = "bfloat16",
    quantize: str = None,
):
    """
    Memuat model kausal (CausalLM) dan tokenizer-nya dari HuggingFace / path lokal.

    Argumen:
        model_name : nama model HuggingFace (mis. "Qwen/Qwen2.5-7B-Instruct")
                     atau path lokal menuju checkpoint model.
        hf_token   : token HuggingFace (opsional, hanya untuk model gated/private).
        device     : device tempat model diletakkan, mis. "cuda", "cuda:0", "cpu".
        dtype      : tipe data bobot model, salah satu "bfloat16" / "float16" / "float32".
        quantize   : "4bit" / "8bit" (bitsandbytes) untuk GPU VRAM kecil (mis. T4 16GB),
                     atau None untuk tanpa kuantisasi. Saat dikuantisasi, bobot di-stream
                     langsung ke GPU (device_map), jadi RAM host tidak perlu menampung
                     bobot fp16 penuh.

    Mengembalikan:
        tuple (model, tokenizer).
    """
    trace_start("model_utils", "load_model_tokenizer")
    trace_input(f"model_name={model_name}, device={device}, dtype={dtype}, quantize={quantize}")
    trace_running()

    # Jika disediakan token, login dulu agar bisa mengakses model gated.
    if hf_token:
        from huggingface_hub import login

        login(token=hf_token)

    # Petakan string dtype menjadi tipe torch yang sesuai.
    torch_dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }.get(dtype, torch.bfloat16)

    # Deteksi ketersediaan & jumlah GPU lebih dulu, karena menentukan cara memuat model.
    cuda_available = torch.cuda.is_available()
    num_gpus = torch.cuda.device_count() if cuda_available else 0

    # Jatuh ke CPU bila GPU (CUDA) tidak tersedia di mesin.
    if device.startswith("cuda") and not cuda_available:
        print("[PERINGATAN] CUDA tidak tersedia di mesin ini, beralih ke CPU.")
        device = "cpu"

    # Konfigurasi kuantisasi (opsional) untuk GPU VRAM kecil (mis. T4 16GB) yang tidak
    # muat bobot fp16/bf16 7B saat prompt few-shot panjang. bitsandbytes MEMAKSA device_map
    # (bukan None), sehingga bobot di-stream langsung ke GPU — ini sekaligus menghindari
    # OOM RAM host (Colab cuma ~12GB).
    quantization_config = None
    if quantize:
        from transformers import BitsAndBytesConfig

        if quantize == "4bit":
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_use_double_quant=True,
            )
        elif quantize == "8bit":
            quantization_config = BitsAndBytesConfig(load_in_8bit=True)
        else:
            raise ValueError(f"quantize tidak dikenal: {quantize!r} (pilih '4bit' atau '8bit')")

    # Sharding 1 model ke >1 GPU: pakai device_map="balanced" supaya bobot DIPAKSA dibelah
    # merata ke semua GPU (mis. Llama-8B / SahabatAI-8B ~16GB -> 8GB + 8GB). Sengaja
    # "balanced", BUKAN "auto": model 7B fp16/bf16 (~14.5GB) masih muat di 1 GPU 16GB,
    # sehingga "auto" menaruhnya di 1 GPU saja -> prompt few-shot yang panjang (~1800 token)
    # lalu OOM karena sisa VRAM cuma ~0.5GB. "balanced" memastikan tiap GPU cuma ~7GB.
    # Kalau cuma 1 GPU, tetap pakai .to(device) supaya device sepenuhnya kita kontrol.
    # Pengecualian: saat kuantisasi, device_map WAJIB dipakai (bitsandbytes), dan "auto"
    # sudah cukup karena bobot 8bit/4bit jauh lebih kecil.
    if quantize:
        use_device_map_auto = True
        device_map = "balanced" if num_gpus > 1 else "auto"
    else:
        use_device_map_auto = device.startswith("cuda") and num_gpus > 1
        device_map = "balanced" if use_device_map_auto else None

    tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token or None)

    # Saat kuantisasi, jangan kirim torch_dtype level-atas (bitsandbytes yang mengatur
    # tipe komputasi lewat quantization_config; mengirim keduanya memicu warning).
    model_kwargs = dict(
        token=hf_token or None,
        device_map=device_map,
        quantization_config=quantization_config,
    )
    if not quantize:
        model_kwargs["torch_dtype"] = torch_dtype
    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)

    # Beberapa tokenizer tidak memiliki pad_token_id. Pinjam eos_token_id agar
    # proses tokenisasi (terutama saat batching) tidak error.
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Bila TIDAK pakai device_map="auto", pindahkan model ke device eksplisit.
    # (Dengan device_map="auto", model sudah diletakkan otomatis & TIDAK boleh di-.to().)
    if not use_device_map_auto:
        model = model.to(device)

    model.eval()

    trace_output("model & tokenizer siap dipakai")
    return model, tokenizer


def generate_answer(
    prompt: str,
    tokenizer,
    model,
    device: str,
    max_new_tokens: int = 15,
    return_scores: bool = False,
):
    """
    Menjalankan generasi teks (greedy search) untuk SATU prompt.

    Argumen:
        prompt         : teks prompt lengkap yang akan diberikan ke model.
        tokenizer      : objek tokenizer.
        model          : objek model kausal.
        device         : device model ("cuda", "cpu", dst).
        max_new_tokens : maksimum jumlah token baru yang dihasilkan.
        return_scores  : bila True, kembalikan juga probabilitas tiap token hasil.

    Mengembalikan:
        - return_scores=False -> str (jawaban mentah dari model)
        - return_scores=True  -> tuple (jawaban: str, subtoken: list[str], skor: list[float])
    """
    # CATATAN (mode REPRODUKSI baseline): prompt MENTAH langsung di-tokenize TANPA
    # chat template — persis seperti yang dilakukan reference/ (Rafi). Chat template
    # sengaja dimatikan dulu agar hasil sebanding dengan baseline; bisa diaktifkan
    # kembali nanti untuk eksperimen lanjutan.

    # Tokenisasi prompt menjadi tensor, lalu pindahkan ke device yang sama dengan model.
    inputs = tokenizer([prompt], return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # greedy search -> output deterministik (bisa diulang)
            return_dict_in_generate=True,
            output_scores=True,
        )

    # Panjang token input (prompt). Token setelahnya adalah token HASIL generasi.
    input_length = inputs.input_ids.shape[1]
    generated_tokens = outputs.sequences[:, input_length:]

    # Ubah token hasil generasi menjadi teks jawaban (tanpa skip_special_tokens,
    # mengikuti reference/ agar kolom original_answer persis sama).
    answer = tokenizer.batch_decode(generated_tokens)[0]

    if not return_scores:
        return answer

    # (Opsional) Hitung probabilitas tiap token hasil generasi.
    # Berguna untuk analisis confidence model pada tiap subtoken.
    transition_scores = model.compute_transition_scores(
        outputs.sequences, outputs.scores, normalize_logits=True
    )

    subtokens = []
    scores = []
    for tok, score in zip(generated_tokens[0], transition_scores[0]):
        subtokens.append(tokenizer.decode(tok))
        # score adalah log-probabilitas -> ubah ke probabilitas dengan exp()
        raw = score.detach().cpu().numpy() if device.startswith("cuda") else score.detach().numpy()
        scores.append(float(np.exp(raw)))

    return answer, subtokens, scores


# =============================================================================
# EKSPERIMEN 3 — Output terstruktur (Pydantic) dengan CONSTRAINED DECODING.
# Tanpa library tambahan: hanya LogitsProcessor bawaan transformers.
# =============================================================================
class TrieConstrainedLogitsProcessor(LogitsProcessor):
    """
    LogitsProcessor yang memblokir (skor = -inf) semua token yang akan membuat
    output keluar dari daftar output valid (schema.CANDIDATE_OUTPUTS).

    Dipanggil oleh model.generate() di SETIAP langkah, sebelum token dipilih.
    Karena decoding tetap greedy, model memilih token dengan skor tertinggi di antara
    token yang masih diizinkan.
    """

    def __init__(self, trie: TokenTrie, prompt_length: int, eos_token_id: int):
        self.trie = trie
        self.prompt_length = prompt_length
        self.eos_token_id = eos_token_id

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        # input_ids berisi prompt + token yang sudah di-generate; batch size = 1.
        generated = input_ids[0, self.prompt_length:].tolist()
        allowed = allowed_token_ids(self.trie, generated, self.eos_token_id)
        mask = torch.full_like(scores, float("-inf"))
        mask[:, allowed] = 0.0
        return scores + mask


def generate_answer_structured(
    prompt: str,
    tokenizer,
    model,
    device: str,
    return_scores: bool = False,
):
    """
    Generasi greedy dengan CONSTRAINED DECODING: output DIJAMIN tepat satu dari
    schema.CANDIDATE_OUTPUTS, mis. '{"label":"penjaja_seks"}'.

    Perbedaan dengan generate_answer():
        - ada TrieConstrainedLogitsProcessor yang membatasi token,
        - max_new_tokens dihitung otomatis (panjang output valid terpanjang + 1 EOS),
          jadi tidak bergantung pada argumen --max_new_tokens,
        - jawaban di-decode dengan skip_special_tokens=True (tanpa </s> dll.),
          karena yang dibutuhkan adalah string JSON bersih untuk divalidasi Pydantic.
    Hal lain sama: prompt mentah tanpa chat template, do_sample=False (greedy).

    Mengembalikan:
        - return_scores=False -> str (JSON)
        - return_scores=True  -> tuple (jawaban, subtoken, probabilitas per subtoken).
          Probabilitas di sini sudah DINORMALISASI hanya di antara token yang
          diizinkan, jadi bisa dibaca sebagai keyakinan model memilih label tsb
          di antara 4 label.
    """
    inputs = tokenizer([prompt], return_tensors="pt").to(device)
    prompt_ids = inputs.input_ids[0].tolist()
    prompt_length = len(prompt_ids)

    eos_token_id = tokenizer.eos_token_id
    sequences, _ = candidate_token_ids(tokenizer, prompt, prompt_ids, CANDIDATE_OUTPUTS)
    trie = TokenTrie(sequences)
    processor = TrieConstrainedLogitsProcessor(trie, prompt_length, eos_token_id)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=trie.max_len + 1,
            do_sample=False,  # greedy -> deterministik, sama seperti Eksperimen 1 & 2
            logits_processor=LogitsProcessorList([processor]),
            eos_token_id=eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            return_dict_in_generate=True,
            output_scores=True,
        )

    generated_tokens = outputs.sequences[:, prompt_length:]
    answer = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0].strip()

    if not return_scores:
        return answer

    transition_scores = model.compute_transition_scores(
        outputs.sequences, outputs.scores, normalize_logits=True
    )
    subtokens, scores = [], []
    for tok, score in zip(generated_tokens[0], transition_scores[0]):
        subtokens.append(tokenizer.decode(tok))
        scores.append(float(np.exp(score.detach().float().cpu().numpy())))
    return answer, subtokens, scores
