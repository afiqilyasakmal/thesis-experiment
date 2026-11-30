# Eksperimen Klasifikasi Teks (4 Label) — IndoNLU P2 Skenario 2

Port dari repo referensi (`reference/`, kode Rafi & Alvaro) ke klasifikasi **4 label**:

- `non_porno`
- `percakapan_porno`
- `penyebar_konten_porno`
- `penjaja_seks`

Dua eksperimen (hanya beda di cara pilih contoh few-shot):

| Eksperimen | Metode | Mode |
|---|---|---|
| 1 (Rafi) | contoh **random** | zero-shot + few-shot |
| 2 (Alvaro) | contoh **SBERT** `indobert-large-p2` | few-shot saja (4 similarity: cosine/dot/euclidean/manhattan) |

5 LLM: Mistral-7B-Instruct-v0.3, Llama-3.1-8B-Instruct (gated), DeepSeek-LLM-7B-Chat,
Qwen2.5-7B-Instruct, SahabatAI-8B. Decoding greedy, `max_new_tokens=15`.

### Eksperimen 3 — Output terstruktur (Pydantic + constrained decoding)

Mengulang Eksperimen 1 & 2 dengan **model, dtype, dan contoh few-shot yang sama persis**,
tetapi output model **dipaksa** tepat satu label berbentuk JSON sesuai skema Pydantic
(`llm_inference/schema.py`), mis. `{"label":"penjaja_seks"}`. Constrained decoding
diimplementasikan tanpa library tambahan (LogitsProcessor bawaan transformers +
trie token, `llm_inference/constrained.py`). Label diambil dari validasi Pydantic,
bukan heuristik `normalize_answer`.

```bash
python cek_tokenizer_structured.py                     # cek tokenizer 5 model (tanpa GPU)
OUTPUT_MODE=structured ./run_experiment.sh all bert    # hasil di output_pydantic/
python post_processing/ringkasan_eksperimen3.py        # ringkasan + Δ vs Eksperimen 1 & 2
```

Panduan lengkap: `PANDUAN_EKSPERIMEN_3.md`.

## Struktur Folder

```
experiment/
├── config.py                     # konfigurasi terpusat (label, path, 5 model)
├── dataset/                      # train.csv (6.130) & test.csv (2.044)
├── get_example/
│   ├── generate_examples.py      # Tahap 0 — contoh RANDOM
│   └── generate_examples_bert.py # Tahap 0 — contoh SBERT (4 similarity)
├── llm_inference/
│   ├── main.py                   # Tahap 1 entry point
│   ├── inference.py              # loop inferensi + resume (.part)
│   ├── prompts.py                # template zero-shot & few-shot (free & structured)
│   ├── schema.py                 # skema Pydantic output (Eksperimen 3)
│   ├── constrained.py            # trie token untuk constrained decoding (Eksperimen 3)
│   ├── model_utils.py            # load model & greedy generate
│   └── io_utils.py
├── post_processing/evaluate.py   # Tahap 2 — bersihkan jawaban + metrik
├── run_experiment.sh             # otomasi full (random / bert)
├── run_one_model.sh              # 1 model (zero+few) — untuk paralel per GPU
├── run_subset.sh                 # SBERT subset (3× 7B, ada --dtype)
├── hasil-eksperimen-1/           # hasil eksperimen 1 (ringkasan_f1.md)
├── hasil-eksperimen-2/           # hasil eksperimen 2 (ringkasan_f1.md)
├── diagram_alir_penelitian.md    # flowchart (Mermaid)
├── notes.md                      # catatan bug SBERT (negated-distance)
├── REFERENCE_RAFI.md / REFERENCE_ALVARO.md  # tracing kode asli (2 label)
└── requirements.txt
```

## Setup

```bash
# 1) venv
source /path/ke/venv/bin/activate

# 2) torch CUDA (RTX 50-series Blackwell: WAJIB cu128/cu130)
pip install torch --index-url https://download.pytorch.org/whl/cu128

# 3) sisanya
pip install -r requirements.txt

# 4) cek GPU
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Precision per GPU (default `bfloat16`):

| GPU | dtype | catatan |
|---|---|---|
| RTX 5060 Ti (Blackwell) | `bfloat16` | default, aman |
| T4 / Turing (Kaggle) | `float16` | bfloat16 lambat → pakai `DTYPE=float16` |

## Cara Jalanin (ringkas)

Semua skrip dijalankan dari folder `experiment/`.

```bash
# --- Opsi A: full otomatis ---
./run_experiment.sh all        # Eksperimen 1 (random): generate + zero + few + eval
./run_experiment.sh bert       # Eksperimen 2 (SBERT): generate + few + eval (4 similarity)

# --- Opsi B: satu tahap ---
./run_experiment.sh zero       # hanya zero-shot
./run_experiment.sh few        # hanya few-shot random
./run_experiment.sh generate   # hanya generate contoh random
./run_experiment.sh eval       # hanya evaluasi

# --- Opsi C: satu model (untuk paralel antar GPU) ---
./run_one_model.sh "Qwen/Qwen2.5-7B-Instruct:qwen2.5-7b"

# --- Opsi D: SBERT subset (3× 7B), cocok untuk Kaggle T4 ---
DTYPE=float16 ./run_subset.sh
```

Variabel lingkungan yang sering dipakai:

```bash
HF_TOKEN="hf_xxx"     # wajib untuk Llama-3.1-8B (gated)
DEVICE=cuda           # cuda / cpu
NUM_EXAMPLES=5        # contoh few-shot per label
DTYPE=float16         # T4/Kaggle (run_subset.sh atau main.py --dtype)
FORCE=1               # ulang walau output sudah ada
DRY_RUN=1             # hanya cetak perintah
```

Perintah manual (tanpa skrip):

```bash
# Tahap 0 — generate contoh few-shot
python get_example/generate_examples.py \
    --train_file dataset/train.csv --test_file dataset/test.csv \
    --num_examples 5 --output_file dataset/test_with_example.jsonl --seed 42

# Tahap 1 — inferensi (few-shot)
python llm_inference/main.py \
    --input_file_path dataset/test_with_example.jsonl \
    --output_file_path output/few_qwen2.5-7b.jsonl \
    --prompt_type few --num_examples 5 \
    --model_name Qwen/Qwen2.5-7B-Instruct --device cuda --dtype bfloat16

# Tahap 2 — evaluasi
python post_processing/evaluate.py \
    --input_file output/few_qwen2.5-7b.jsonl \
    --output_jsonl output/few_qwen2.5-7b_processed.jsonl \
    --output_csv output/few_qwen2.5-7b_report.csv \
    --prompt_type few --model_name Qwen/Qwen2.5-7B-Instruct
```

Inferensi menulis ke file `.part` lalu di-rename saat selesai → aman di-resume
(jalankan ulang, record yang sudah selesai tidak diulang).

## Hasil

- Ringkasan F1: `hasil-eksperimen-1/ringkasan_f1.md` dan `hasil-eksperimen-2/ringkasan_f1.md`.
- Per-model: file `*_report.csv` + `*_confusion_matrix.png` di folder hasil.
- Flowchart alur: `diagram_alir_penelitian.md`.
- Catatan bug SBERT: `notes.md`.
