"""
buat_test_analisis.py
======================
Rekonstruksi file test_scenario2_dengan_analisis.csv yang dibutuhkan
verify_tetangga_tfidf.py, dari data yang ada di repo:

  - text                : dari dataset/test.csv
  - label (NP/PC/PY/PJ) : pemetaan singkat dari dataset/test.csv
  - jumlah_model_salah  : banyaknya model (dari 5) yang SALAH memprediksi teks tsb,
                          memakai konfigurasi TERBAIK tiap model (mode Pydantic).

Konfigurasi terbaik tiap model (macro-F1 tertinggi):
  mistral manhattan, llama manhattan, deepseek dot, qwen euclidean, sahabatai manhattan

Cara pakai (dari folder experiment/):
    python uji-signifikansi/buat_test_analisis.py
"""

import json

import pandas as pd

SHORT = {
    "non_porno": "NP",
    "percakapan_porno": "PC",
    "penyebar_konten_porno": "PY",
    "penjaja_seks": "PJ",
}

# slug -> nama file konfigurasi terbaik (tanpa .jsonl)
BEST = {
    "mistral-7b": "few_bert_manhattan",
    "llama-3.1-8b": "few_bert_manhattan",
    "deepseek-7b": "few_bert_dot",
    "qwen2.5-7b": "few_bert_euclidean",
    "sahabatai-8b": "few_bert_manhattan",
}


def wrong_idx(slug):
    path = f"output_pydantic/{BEST[slug]}_{slug}_processed.jsonl"
    wrong = set()
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        if d.get("label") is None or d.get("postprocessed_answer") is None:
            continue
        if d["postprocessed_answer"] != d["label"]:
            wrong.add(d["idx"])
    return wrong


def main():
    wrong_sets = {slug: wrong_idx(slug) for slug in BEST}

    test = pd.read_csv("dataset/test.csv")  # kolom text, labels (urutan = idx 0..2043)

    rows = []
    for i, r in test.iterrows():
        n_salah = sum(1 for slug in BEST if i in wrong_sets[slug])
        rows.append({
            "text": r["text"],
            "label": SHORT[r["labels"]],
            "jumlah_model_salah": n_salah,
        })

    out = pd.DataFrame(rows)
    out.to_csv("test_scenario2_dengan_analisis.csv", index=False)
    print("Tersimpan: test_scenario2_dengan_analisis.csv")
    print("Distribusi jumlah_model_salah:")
    print(out["jumlah_model_salah"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
