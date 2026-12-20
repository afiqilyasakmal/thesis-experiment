"""
analisis_extra.py
=================
Dua analisis untuk model EXTRA (Qwen3.5-9B, Ministral-3-8B, SEA-LION-v5-9B):

  1. Per-kelas F1 (non_porno/PC/PY/PJ) pada konfigurasi TERBAIK, structured vs free.
  2. Uji Wilcoxon signed-rank: structured vs free,
       (a) gabungan 3 model x 6 konfigurasi (n = 18),
       (b) per model (n = 6).

Cara pakai (dari folder experiment/):
    python extra/analisis_extra.py
"""

import json
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent  # extra/

LABELS = ["non_porno", "percakapan_porno", "penyebar_konten_porno", "penjaja_seks"]
SLUGS = ["qwen3.5-9b", "ministral-3-8b", "sea-lion-v5-9b"]
SIMS = ["cosine", "dot", "euclidean", "manhattan"]
# konfigurasi terbaik (structured) per model, dari hitung_semua_extra.py
BEST_CFG = {
    "qwen3.5-9b": "bert_manhattan",
    "ministral-3-8b": "bert_euclidean",
    "sea-lion-v5-9b": "bert_manhattan",
}


def load(path: Path):
    yt, yp, n_valid = [], [], 0
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        if d.get("label") is None or d.get("postprocessed_answer") is None:
            continue
        yt.append(d["label"])
        yp.append(d["postprocessed_answer"])
        if d.get("format_valid"):
            n_valid += 1
    return yt, yp, n_valid


def macro_f1(yt, yp):
    return f1_score(yt, yp, labels=LABELS, average="macro", zero_division=0)


def per_class_f1(yt, yp):
    return {l: f1_score(yt, yp, labels=[l], average="macro", zero_division=0) for l in LABELS}


def cfg_paths(slug):
    out = [("zero", f"zero_{slug}"), ("few", f"few_{slug}")]
    for sim in SIMS:
        out.append((f"bert_{sim}", f"few_bert_{sim}_{slug}"))
    return out


def wilcoxon(name, a, b):
    a = np.array(a, float)
    b = np.array(b, float)
    d = b - a
    r = stats.rankdata(np.abs(d))
    wp = float(r[d > 0].sum()) if (d > 0).any() else 0.0
    wm = float(r[d < 0].sum()) if (d < 0).any() else 0.0
    T = min(wp, wm)
    try:
        p = stats.wilcoxon(a, b, method="exact").pvalue
        meth = "eksak"
    except Exception:
        p = stats.wilcoxon(a, b, method="auto").pvalue
        meth = "approx"
    print(f"{name:45s} n={len(a):2d} naik={int((d>0).sum())} turun={int((d<0).sum())} "
          f"W+={wp:5.1f} W-={wm:5.1f} T={T:5.1f} p={p:.6g} ({meth}) "
          f"-> {'SIGNIFIKAN' if p < 0.05 else 'tidak signifikan'}")


def main():
    # kumpulkan macro-F1 structured & free
    struct, free = {}, {}
    for slug in SLUGS:
        for cfg, stem in cfg_paths(slug):
            yt_s, yp_s, _ = load(ROOT / "output_pydantic" / f"{stem}_processed.jsonl")
            yt_f, yp_f, _ = load(ROOT / "output" / f"{stem}_processed.jsonl")
            struct[(slug, cfg)] = macro_f1(yt_s, yp_s)
            free[(slug, cfg)] = macro_f1(yt_f, yp_f)

    # ---------- 1) Per-kelas F1 pada konfigurasi terbaik ----------
    print("=" * 90)
    print("PER-KELAS F1 pada konfigurasi TERBAIK (structured vs free)")
    print("=" * 90)
    for slug in SLUGS:
        cfg = BEST_CFG[slug]
        stem = cfg.replace("bert_", "few_bert_") + "_" + slug
        yt_s, yp_s, nv = load(ROOT / "output_pydantic" / f"{stem}_processed.jsonl")
        yt_f, yp_f, _ = load(ROOT / "output" / f"{stem}_processed.jsonl")
        pc_s = per_class_f1(yt_s, yp_s)
        pc_f = per_class_f1(yt_f, yp_f)
        print(f"\n{slug}  (konfigurasi {cfg}, format valid {nv/len(yt_s):.0%})")
        print(f"{'kelas':22s} {'structured':>11s} {'free':>11s} {'Δ':>9s}")
        for l in LABELS:
            print(f"{l:22s} {pc_s[l]:11.4f} {pc_f[l]:11.4f} {pc_s[l]-pc_f[l]:+9.4f}")

    # ---------- 2) Wilcoxon structured vs free ----------
    print("\n" + "=" * 90)
    print("WILCOXON SIGNED-RANK: structured vs free (Δ = structured - free)")
    print("=" * 90)
    # (a) gabungan n=18
    a_all, b_all = [], []
    for slug in SLUGS:
        for cfg, _ in cfg_paths(slug):
            a_all.append(free[(slug, cfg)])
            b_all.append(struct[(slug, cfg)])
    wilcoxon("(a) GABUNGAN 3 model x 6 konfigurasi", a_all, b_all)
    # (b) per model n=6
    for slug in SLUGS:
        a, b = [], []
        for cfg, _ in cfg_paths(slug):
            a.append(free[(slug, cfg)])
            b.append(struct[(slug, cfg)])
        wilcoxon(f"(b) {slug}", a, b)


if __name__ == "__main__":
    main()
