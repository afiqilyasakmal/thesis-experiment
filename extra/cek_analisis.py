"""
cek_analisis.py
===============
Cek 3 hal untuk Bab 4 (model extra), semuanya dari data:

  1. Distribusi label prediksi Qwen3.5 dot (structured) vs Qwen2.5 dot
     — investigasi penurunan Qwen3.5 Pydantic dot.
  2. Bentuk jawaban mode manual (free) Qwen3.5 vs Ministral
     — bukti hipotesis "Qwen3.5 sudah menjawab label bersih di mode manual".
  3. Paired bootstrap (1000x) untuk signifikansi Δ = structured − free per konfigurasi.

Cara pakai (di dalam container, venv .env-extra aktif):
    python extra/cek_analisis.py
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from sklearn.utils import resample

PROJECT_ROOT = Path(__file__).resolve().parents[1]

LABELS = ["non_porno", "percakapan_porno", "penyebar_konten_porno", "penjaja_seks"]
CFGS = ["zero", "few", "few_bert_cosine", "few_bert_dot", "few_bert_euclidean", "few_bert_manhattan"]


def load_processed(path):
    yt, yp = [], []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        if d.get("label") is not None and d.get("postprocessed_answer") is not None:
            yt.append(d["label"])
            yp.append(d["postprocessed_answer"])
    return yt, yp


def load_raw(path):
    recs = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            recs.append(json.loads(line))
    return recs


def macro_f1(yt, yp):
    return f1_score(yt, yp, labels=LABELS, average="macro", zero_division=0)


def categorize(ans):
    a = (ans or "").strip()
    if a in LABELS:
        return "label_eksak"
    if a == "failed_to_get_inference_result":
        return "failed"
    if a.startswith("{") and a.endswith("}"):
        return "json"
    return "lainnya"


# =====================================================================
# CHECK 1 — distribusi prediksi dot (structured), Qwen3.5 vs Qwen2.5
# =====================================================================
print("=" * 70)
print("CHECK 1: distribusi prediksi few_bert_dot (structured)")
print("=" * 70)
for slug, path in [
    ("qwen3.5-9b", PROJECT_ROOT / "extra/output_pydantic/few_bert_dot_qwen3.5-9b_processed.jsonl"),
    ("qwen2.5-7b", PROJECT_ROOT / "output_pydantic/few_bert_dot_qwen2.5-7b_processed.jsonl"),
]:
    yt, yp = load_processed(path)
    print(f"\n[{slug}]")
    print("  TRUE:", dict(Counter(yt)))
    print("  PRED:", dict(Counter(yp)))
    m = defaultdict(Counter)
    for t, p in zip(yt, yp):
        m[t][p] += 1
    for t in LABELS:
        print(f"  {t:25s} -> {dict(m[t])}")


# =====================================================================
# CHECK 2 — bentuk jawaban manual (free)
# =====================================================================
print("\n" + "=" * 70)
print("CHECK 2: bentuk original_answer mode MANUAL (free)")
print("=" * 70)
for slug in ["qwen3.5-9b", "ministral-3-8b"]:
    for cfg in ["zero", "few_bert_manhattan"]:
        path = PROJECT_ROOT / f"extra/output/{cfg}_{slug}.jsonl"
        recs = load_raw(path)
        cats = Counter(categorize(r.get("original_answer")) for r in recs)
        n = len(recs)
        print(f"\n[{slug} | {cfg}]  ({n} record)")
        for k in ["label_eksak", "json", "lainnya", "failed"]:
            print(f"  {k:12s}: {cats.get(k, 0)}  ({cats.get(k, 0) / n:.1%})")
        contoh = [r["original_answer"] for r in recs if categorize(r.get("original_answer")) == "lainnya"][:5]
        for x in contoh:
            print("   contoh 'lainnya':", repr(x))


# =====================================================================
# CHECK 3 — paired bootstrap signifikansi Δ
# =====================================================================
print("\n" + "=" * 70)
print("CHECK 3: paired bootstrap 1000x, Δ Macro-F1 = structured − free")
print("=" * 70)
rng = np.random.default_rng(42)
for slug in ["qwen3.5-9b", "ministral-3-8b"]:
    print(f"\n[{slug}]")
    for cfg in CFGS:
        s_yt, s_yp = load_processed(PROJECT_ROOT / f"extra/output_pydantic/{cfg}_{slug}_processed.jsonl")
        f_yt, f_yp = load_processed(PROJECT_ROOT / f"extra/output/{cfg}_{slug}_processed.jsonl")
        n = len(s_yt)
        diffs = []
        for _ in range(1000):
            idx = resample(range(n), n_samples=n, random_state=None)
            ds = (macro_f1([s_yt[i] for i in idx], [s_yp[i] for i in idx])
                  - macro_f1([f_yt[i] for i in idx], [f_yp[i] for i in idx]))
            diffs.append(ds)
        diffs = np.array(diffs)
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        sig = "SIGNIFIKAN" if (lo > 0 or hi < 0) else "tidak signifikan"
        print(f"  {cfg:20s} Δ={diffs.mean():+.4f}  CI95=[{lo:+.4f}, {hi:+.4f}]  → {sig}")
