"""Verifikasi: label mayoritas 5 teks train termirip (TF-IDF) vs label sebenarnya.

Cara pakai:
    python verify_tetangga_tfidf.py train.csv test_scenario2_dengan_analisis.csv

train.csv  : kolom text, labels (data train 6.130 teks)
CSV kedua  : hasil analisis (kolom text, label, jumlah_model_salah)
"""
import sys
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MAP = {"non_porno": "NP", "non_porno_non_prostitusi": "NP", "percakapan_porno": "PC",
       "penyebar_konten_porno": "PY", "penjaja_seks": "PJ"}

train = pd.read_csv(sys.argv[1])
test = pd.read_csv(sys.argv[2], keep_default_na=False)
train_label = train["labels"].map(MAP).values

# 1. Ubah semua teks menjadi vektor TF-IDF (kosakata dari train + test, hanya huruf a-z)
vec = TfidfVectorizer(sublinear_tf=True, token_pattern=r"[a-z]+")
vec.fit(pd.concat([train["text"], test["text"]]))
X_train = vec.transform(train["text"])
X_test = vec.transform(test["text"])

# 2. Untuk setiap teks test, cari 5 teks train dengan cosine similarity tertinggi
sim = cosine_similarity(X_test, X_train)
top5 = np.argsort(-sim, axis=1, kind="stable")[:, :5]

# 3. Ambil label yang paling sering muncul di antara 5 tetangga itu
test["mayoritas_5"] = [Counter(train_label[idx]).most_common(1)[0][0] for idx in top5]
test["cocok"] = test["mayoritas_5"] == test["label"]

# 4. Bandingkan dua kelompok teks
for nama, k in [("Benar oleh kelima model", 0), ("Salah oleh kelima model", 5)]:
    g = test[test["jumlah_model_salah"] == k]
    print(f"{nama:26s} n = {len(g):4d}  cocok = {g['cocok'].sum():4d}  ({g['cocok'].mean()*100:.2f}%)")
