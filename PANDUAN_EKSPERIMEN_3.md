# Panduan Eksperimen 3 — Output Terstruktur (Pydantic + Constrained Decoding)

> Permintaan dosen: *"Modify Rafi and Alvaro's prompting technique to implement Pydantic
> output structuring and run using the exactly same model."*
> Output model **dipaksa** tepat 1 label, tanpa library tambahan selain `pydantic`.

---

## 0. Ringkasan perubahan

| File | Status | Isi |
|---|---|---|
| `llm_inference/schema.py` | **baru** | Skema Pydantic `HasilKlasifikasi(label: Literal[4 label])`. Satu-satunya sumber format output. |
| `llm_inference/constrained.py` | **baru** | Trie token + aturan token yang boleh dipilih (pure Python, tanpa torch). |
| `llm_inference/model_utils.py` | ubah | + `TrieConstrainedLogitsProcessor` dan `generate_answer_structured()`. `generate_answer()` lama **tidak diubah**. |
| `llm_inference/prompts.py` | ubah | + `build_zero_shot_prompt_structured`, `build_few_shot_prompt_structured`. Prompt lama **byte-identik** (sudah diuji di 2.044 data, zero & few). |
| `llm_inference/inference.py` | ubah | + parameter `output_mode` (`free`/`structured`) dan `limit`. |
| `llm_inference/main.py` | ubah | + argumen `--output_mode` dan `--limit`. |
| `post_processing/evaluate.py` | ubah | + `--output_mode structured`: label dari validasi Pydantic (bukan heuristik) + format validity rate. |
| `post_processing/ringkasan_eksperimen3.py` | **baru** | Tabel ringkasan + Δ Macro-F1 terhadap Eksperimen 1 & 2. |
| `cek_tokenizer_structured.py` | **baru** | Cek cepat tokenizer 5 model (tanpa GPU). |
| `run_experiment.sh`, `run_one_model.sh`, `run_subset.sh` | ubah | + env `OUTPUT_MODE=structured` → hasil ke `output_pydantic/`. Default tetap `free`. |
| `requirements.txt` | ubah | + `pydantic>=2`. |

Semua default tetap seperti sebelumnya. Tanpa `OUTPUT_MODE=structured` / `--output_mode structured`,
kode berperilaku **persis** seperti Eksperimen 1 & 2.

---

## 1. Pasang perubahan di VS Code

Buka terminal VS Code di folder `experiment/`.

**1a. Buat branch dulu** (supaya mudah kembali):

```bash
git checkout -b eksperimen-3
```

**1b. Opsi A — pakai patch (disarankan).** Taruh `eksperimen3.patch` di folder `experiment/`, lalu:

```bash
git apply --check eksperimen3.patch   # tidak ada output = aman
git apply eksperimen3.patch
git status                            # harus muncul file-file di tabel bagian 0
```

**Opsi B — salin file.** Kalau `git apply --check` gagal (misal kamu sudah mengubah file
yang sama), salin isi folder `file_lengkap/` dari zip ke `experiment/` dan timpa
file yang ada.

**1c. Pasang file contoh few-shot asli** ke `dataset/`:

Salin **semua isi** folder `dataset_contoh_fewshot/` di zip (5 file `.jsonl` +
`MD5SUMS_contoh_fewshot.txt`) ke `experiment/dataset/`:

```
dataset/test_with_example.jsonl
dataset/test_with_example_bert_cosine.jsonl
dataset/test_with_example_bert_dot.jsonl
dataset/test_with_example_bert_euclidean.jsonl
dataset/test_with_example_bert_manhattan.jsonl
dataset/MD5SUMS_contoh_fewshot.txt
```

Kalau di `dataset/` server sudah ada file dengan nama sama dari run lama, **timpa saja**.
Lalu cek isinya utuh:

```bash
(cd dataset && md5sum -c MD5SUMS_contoh_fewshot.txt)   # kelima baris harus "OK"
```

> **Kenapa penting:** file ini direkonstruksi dari field `examples` pada hasil
> Eksperimen 1 & 2, jadi contohnya **persis sama** dengan yang dipakai dulu. Kalau file
> ini tidak ada, skrip akan meng-generate ulang dan contoh SBERT bisa sedikit berbeda,
> sehingga syarat "exactly the same" tidak terpenuhi. Skrip otomatis **melewati**
> tahap generate bila file sudah ada.

**1d. Pastikan pydantic terpasang** (biasanya sudah ikut terpasang):

```bash
pip install "pydantic>=2"
```

---

## 2. Cek tokenizer (tanpa GPU, ±2–5 menit)

```bash
export HF_TOKEN=hf_xxx          # untuk Llama-3.1-8B (gated)
python cek_tokenizer_structured.py
```

Yang diharapkan: tiap model mencetak 4 baris `{"label":"..."} -> N token [...]`, nilai
`max_new_tokens otomatis`, dan baris terakhir **`HASIL: SEMUA OK`**.

Kalau ada model yang `GAGAL`, berhenti di sini dan lihat bagian 7 (Troubleshooting).

---

## 3. Smoke test: 50 data per model (±10–20 menit)

Tujuannya: memastikan semuanya jalan di GPU dan mengukur kecepatan.

```bash
for m in "mistralai/Mistral-7B-Instruct-v0.3:mistral-7b" \
         "meta-llama/Llama-3.1-8B-Instruct:llama-3.1-8b" \
         "deepseek-ai/deepseek-llm-7b-chat:deepseek-7b" \
         "Qwen/Qwen2.5-7B-Instruct:qwen2.5-7b" \
         "GoToCompany/llama3-8b-cpt-sahabatai-v1-instruct:sahabatai-8b"; do
  repo="${m%%:*}"; slug="${m##*:}"
  python llm_inference/main.py \
    --input_file_path dataset/test_with_example.jsonl \
    --output_file_path "output_smoke/few_${slug}.jsonl" \
    --prompt_type few --num_examples 5 \
    --model_name "$repo" --device cuda --hf_token "$HF_TOKEN" \
    --output_mode structured --limit 50
  python post_processing/evaluate.py \
    --input_file "output_smoke/few_${slug}.jsonl" \
    --output_jsonl "output_smoke/few_${slug}_processed.jsonl" \
    --output_csv "output_smoke/few_${slug}_report.csv" \
    --output_mode structured --prompt_type few --model_name "$repo"
done 2>&1 | tee log_smoke.txt
```

Periksa di `log_smoke.txt`:

1. **`Format valid (Pydantic): 50/50 (100.00%)`** untuk kelima model.
2. Contoh jawaban di "TOP 10 HASIL INFERENSI" berbentuk `{"label":"..."}`.
3. Baris `[progres] 50/50 record (XX.XXs)`. Estimasi satu run penuh ≈ `XX / 50 × 2044` detik.
   Total Eksperimen 3 = 30 run (10 random + 20 SBERT).

> Folder `output_smoke/` sengaja terpisah. **Jangan** pakai `--limit` dengan
> `run_experiment.sh`, karena file 50 baris akan dianggap "sudah selesai" dan di-skip.

---

## 4. Full run

Jalankan di dalam `tmux` supaya tidak putus kalau SSH terputus:

```bash
tmux new -s eksp3
cd /path/ke/experiment && source /path/ke/venv/bin/activate
export HF_TOKEN=hf_xxx

# Eksperimen 3a — metode Rafi (random): 5 model x {zero, few} = 10 run
OUTPUT_MODE=structured ./run_experiment.sh all 2>&1 | tee log_eksp3_random.txt

# Eksperimen 3b — metode Alvaro (SBERT): 5 model x 4 similarity = 20 run
OUTPUT_MODE=structured ./run_experiment.sh bert 2>&1 | tee log_eksp3_sbert.txt
```

Keluar dari tmux tanpa menghentikan proses: `Ctrl+B` lalu `D`.
Masuk lagi: `tmux attach -t eksp3`.

- Hasil ada di **`output_pydantic/`**. Hasil lama di `output/` tidak tersentuh.
- Kalau proses terputus, jalankan ulang perintah yang sama. Inferensi lanjut dari
  record terakhir (file `.part`), dan run yang sudah selesai di-skip.
- Di akhir log ada tabel **"WAKTU INFERENSI PER MODEL"**. Simpan untuk skripsi.
- Kalau Eksperimen 1 & 2 dulu dijalankan dengan `float16` (Kaggle T4), jalankan ulang
  model tersebut dengan dtype yang sama supaya setara (lihat bagian 6).

---

## 5. Ringkasan hasil

```bash
python post_processing/ringkasan_eksperimen3.py \
  --dir output_pydantic \
  --baseline_dirs hasil-eksperimen-1 hasil-eksperimen-2

mkdir -p hasil-eksperimen-3 && cp output_pydantic/* hasil-eksperimen-3/
```

Hasilnya `ringkasan_eksperimen3.md` / `.csv` dengan kolom: format valid, accuracy,
Macro-F1, **Macro-F1 teks bebas (Eksperimen 1/2)**, **Δ Macro-F1**, weighted-F1, dan
F1 per kelas.

---

## 6. Penjelasan untuk bab metodologi

### Yang dibuat SAMA vs yang BERUBAH

| Variabel | Eksperimen 1 & 2 | Eksperimen 3 |
|---|---|---|
| 5 checkpoint model | sama | **sama** |
| dtype, greedy (`do_sample=False`), tanpa chat template | sama | **sama** |
| Data uji (2.044) & contoh few-shot | sama | **sama** (file contoh direkonstruksi dari hasil lama) |
| Teks tugas & definisi 4 label di prompt | sama | **sama** |
| Baris instruksi format keluaran | "label hanya dapat berupa: ..." | "JSON dengan format `{"label":"<label>"}` ..." |
| Format jawaban di contoh few-shot | `Jawaban: penjaja_seks` | `Jawaban: {"label":"penjaja_seks"}` |
| Decoding | bebas, `max_new_tokens=15` | **dibatasi** ke 4 output valid, `max_new_tokens` otomatis |
| Penentuan label | heuristik `normalize_answer` | validasi skema Pydantic |

### Cara kerja constrained decoding (tanpa library tambahan)

1. Skema Pydantic menghasilkan tepat 4 output valid, misalnya `{"label":"non_porno"}`.
2. Keempat output di-tokenisasi dengan tokenizer model, dalam konteks prompt, lalu disusun
   menjadi **trie** (pohon prefiks token).
3. Saat `model.generate()`, `TrieConstrainedLogitsProcessor` dipanggil di setiap langkah.
   Semua token yang tidak berada di jalur trie diberi skor `-inf`. Setelah satu jalur
   lengkap, hanya token EOS yang boleh.
4. Decoding tetap **greedy**: model memilih token dengan skor tertinggi di antara token
   yang diizinkan. Jadi label tetap keputusan model; yang dibuang hanya pilihan yang
   keluar format.
5. Output divalidasi dengan `HasilKlasifikasi.model_validate_json()`. Dengan constrained
   decoding validasinya selalu lolos. Baris yang `invalid_format` hanya muncul bila
   inferensi baris itu error (misalnya OOM).

`LogitsProcessor` adalah mekanisme bawaan `transformers`, jadi tidak ada dependensi baru
selain `pydantic`.

### Catatan / keterbatasan yang layak ditulis

- **Keputusan diambil token per token**, sama seperti greedy decoding biasa. Label yang
  awalan tokennya sama (misalnya `penyebar_...` dan `penjaja_...` yang bisa sama-sama
  diawali token `pen`) diputuskan di token yang membedakan keduanya. Ini sifat standar
  constrained decoding berbasis token.
- Constrained decoding bisa "memaksa" model ke jalur yang kurang alami baginya. Karena
  itu format JSON yang sama ditulis juga di instruksi dan di contoh few-shot.
- Hanya tokenisasi kanonik tiap label yang diizinkan (satu cara pemecahan token per
  label). Ini praktik umum dan tidak memengaruhi greedy decoding.
- **Contoh SBERT SahabatAI di Eksperimen 2 sedikit berbeda** dari 4 model lain: 1 baris
  (cosine, euclidean; hanya urutan contoh) dan 2 baris (manhattan; 1 contoh tertukar)
  dari 2.044. Eksperimen 3 memakai versi 4 model mayoritas untuk semua model. Dampaknya
  dapat diabaikan, tetapi sebaiknya disebut.
- **Jika** sebagian run Eksperimen 1/2 dulu memakai `float16` (Kaggle T4) dan sebagian
  `bfloat16` (server), perbedaan presisi bisa mengubah sedikit output greedy. Untuk
  perbandingan yang paling bersih, jalankan versi structured dengan dtype yang sama
  seperti baseline-nya (`--dtype float16` pada `main.py` / `DTYPE=float16` pada
  `run_subset.sh`).

### Opsional: confidence per label

Tambahkan `--return_scores` pada `main.py`. Untuk mode structured, `list_subtoken_score`
berisi probabilitas tiap token yang **sudah dinormalisasi hanya di antara token yang
diizinkan**, sehingga token penentu label bisa dibaca sebagai keyakinan model memilih
label tersebut dibanding label lain.

---

## 7. Troubleshooting

| Gejala | Penyebab & solusi |
|---|---|
| `git apply --check` error | File yang sama sudah kamu ubah. Pakai Opsi B (salin `file_lengkap/`). |
| `ModuleNotFoundError: pydantic` | `pip install "pydantic>=2"` di venv yang aktif. |
| `cek_tokenizer_structured.py`: `Tokenisasi kandidat ... tidak bisa di-decode kembali` | Tokenizer model tsb memecah JSON secara tidak biasa. Kirim log-nya untuk dicek; jangan lanjut full run untuk model itu. |
| Llama gagal unduh (401/403) | `HF_TOKEN` belum di-export, atau belum klik "Agree" di halaman model HuggingFace. |
| `Format valid` < 100% | Ada baris dengan `original_answer = failed_to_get_inference_result` (error saat inferensi, biasanya OOM). Jalankan ulang dengan `--verbose` untuk melihat error-nya. |
| CUDA OOM | Model 8B memakai 2 GPU otomatis. Pastikan tidak ada proses lain di GPU (`nvidia-smi`). |
| Skrip langsung `[skip] sudah ada` | File output sudah ada di `output_pydantic/`. Hapus file itu atau pakai `FORCE=1`. |

---

## 8. Kalau mau pakai asisten AI di VS Code

Contoh instruksi yang aman untuk asisten coding (misalnya DeepSeek):

> Repo ini sudah berisi implementasi Eksperimen 3 (lihat `PANDUAN_EKSPERIMEN_3.md`).
> Jelaskan alur `--output_mode structured` dari `main.py` sampai `evaluate.py`.
> JANGAN mengubah `build_zero_shot_prompt`, `build_few_shot_prompt`, `generate_answer`,
> atau `normalize_answer`, karena keempatnya harus tetap identik dengan Eksperimen 1 & 2.
> Jangan menambah library baru (Outlines, guidance, dll.).
