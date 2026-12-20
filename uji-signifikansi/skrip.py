"""
skrip.py
========
Uji Wilcoxon signed-rank DENGAN SATUAN PASANGAN PER MODEL (n = 5),
meniru persis cara Rafi (2025) dan Alvaro / Widyadharma (2025).

Kenapa skrip ini ada?
  Rafi dan Alvaro membentuk SATU pasangan per model, sehingga n = jumlah model.
  Dengan n = 5, p-value terkecil yang mungkin = 2 / 2^5 = 0.0625 (> 0.05),
  jadi hasilnya TIDAK PERNAH bisa signifikan — inilah keterbatasan mereka.

Perbandingan yang dihitung (semua pakai macro-F1):
  U1  : zero-shot  vs few-shot acak (manual)            -> gaya Rafi
  U2  : acak       vs median 4 fungsi similarity (manual) -> gaya Alvaro
  U3  : manual     vs Pydantic (median 6 konfigurasi/model) -> kontribusi baru

Langkah per uji:
  1. d_i = B_i - A_i
  2. beri peringkat 1..n pada |d_i| (terkecil -> peringkat 1)
  3. W+ = jumlah peringkat d>0 ;  W- = jumlah peringkat d<0
  4. T  = min(W+, W-)
  5. p  = eksak dari distribusi Wilcoxon (2/2^n bila semua searah)

Cara pakai (dari folder experiment/):
    python uji-signifikansi/skrip.py
"""

import numpy as np
from scipy import stats

ALPHA = 0.05
MODELS = ["mistral", "llama", "deepseek", "qwen", "sahabatai"]

# ---------------------------------------------------------------------------
# Macro-F1 manual (Eksperimen 1 & 2)
# ---------------------------------------------------------------------------
ZERO = {  # zero-shot (hasil-eksperimen-1)
    "mistral": 0.4051, "llama": 0.4037, "deepseek": 0.2433,
    "qwen": 0.3320, "sahabatai": 0.4541,
}
FEW_RND = {  # few-shot acak (hasil-eksperimen-1)
    "mistral": 0.6180, "llama": 0.3266, "deepseek": 0.2492,
    "qwen": 0.6444, "sahabatai": 0.6570,
}
SBERT = {  # few-shot SBERT, 4 fungsi similarity (hasil-eksperimen-2)
    "mistral": [0.6346, 0.6087, 0.6414, 0.6446],
    "llama": [0.4688, 0.5194, 0.4664, 0.4686],
    "deepseek": [0.3016, 0.3144, 0.3124, 0.3181],
    "qwen": [0.6852, 0.6583, 0.6813, 0.6862],
    "sahabatai": [0.6708, 0.6331, 0.6917, 0.6879],
}

# ---------------------------------------------------------------------------
# Macro-F1 Pydantic (Eksperimen 3)
# ---------------------------------------------------------------------------
P_ZERO = {
    "mistral": 0.3911, "llama": 0.5221, "deepseek": 0.3358,
    "qwen": 0.4246, "sahabatai": 0.5320,
}
P_FEW = {
    "mistral": 0.6468, "llama": 0.6779, "deepseek": 0.3660,
    "qwen": 0.6766, "sahabatai": 0.6858,
}
P_SBERT = {
    "mistral": [0.6768, 0.6332, 0.6740, 0.6928],
    "llama": [0.7131, 0.6576, 0.7110, 0.7256],
    "deepseek": [0.3824, 0.4097, 0.3638, 0.3757],
    "qwen": [0.7258, 0.6981, 0.7290, 0.7143],
    "sahabatai": [0.7177, 0.6910, 0.7290, 0.7329],
}


def wilcoxon_per_model(nama, a: dict, b: dict):
    """Wilcoxon signed-rank, satu pasangan per model (n = len(MODELS))."""
    A = np.array([a[m] for m in MODELS], dtype=float)
    B = np.array([b[m] for m in MODELS], dtype=float)
    d = B - A
    ranks = stats.rankdata(np.abs(d))  # peringkat 1..n dari |d| terkecil

    Wp = float(ranks[d > 0].sum()) if (d > 0).any() else 0.0
    Wm = float(ranks[d < 0].sum()) if (d < 0).any() else 0.0
    T = min(Wp, Wm)
    p = stats.wilcoxon(A, B, method="exact").pvalue

    print(f"\n=== {nama} ===")
    print(f"{'model':10s} {'A':>8s} {'B':>8s} {'d=B-A':>9s} {'rank|d|':>8s}")
    order = np.argsort(np.abs(d))  # tampilkan urut dari |d| terkecil
    for i in order:
        print(f"{MODELS[i]:10s} {A[i]:8.4f} {B[i]:8.4f} {d[i]:+9.4f} {ranks[i]:8.0f}")
    naik = int((d > 0).sum())
    turun = int((d < 0).sum())
    print(f"n = {len(MODELS)} | naik = {naik} | turun = {turun}")
    print(f"W+ = {Wp:.0f} | W- = {Wm:.0f} | T = min(W+,W-) = {T:.0f}")
    print(f"p (eksak) = {p:.6g}  ->  "
          f"{'SIGNIFIKAN' if p < ALPHA else 'TIDAK SIGNIFIKAN'} (alpha = {ALPHA})")
    print(f"p terkecil yg mungkin utk n={len(MODELS)} = 2/2^{len(MODELS)} = {2/2**len(MODELS):.4f}")
    return p


def main():
    print("=" * 70)
    print("WILCOXON SIGNED-RANK — SATU PASANGAN PER MODEL (cara Rafi/Alvaro)")
    print("=" * 70)

    # U1: zero vs few acak (manual) — gaya Rafi
    wilcoxon_per_model("U1 — zero-shot vs few-shot acak (manual), gaya Rafi",
                       ZERO, FEW_RND)

    # U2: acak vs median 4 similarity (manual) — gaya Alvaro
    median_sbert = {m: float(np.median(SBERT[m])) for m in MODELS}
    wilcoxon_per_model("U2 — acak vs median 4 similarity (manual), gaya Alvaro",
                       FEW_RND, median_sbert)

    # U3: manual vs Pydantic (median 6 konfigurasi per model)
    median_manual = {m: float(np.median([ZERO[m], FEW_RND[m]] + SBERT[m])) for m in MODELS}
    median_pydantic = {m: float(np.median([P_ZERO[m], P_FEW[m]] + P_SBERT[m])) for m in MODELS}
    wilcoxon_per_model("U3 — manual vs Pydantic (median 6 konfigurasi per model)",
                       median_manual, median_pydantic)


if __name__ == "__main__":
    main()
