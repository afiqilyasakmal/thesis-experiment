"""
hitung_semua_extra.py
=====================
Ringkasan model EXTRA (Qwen3.5-9B, Ministral-3-8B, SEA-LION-v5-9B):

  1. Tabel per model x konfigurasi: macro-F1 structured vs free, format validity, Δ.
  2. Perbandingan model baru vs 5 model lama (macro-F1 terbaik, mode structured).

Membaca langsung dari:
    extra/output_pydantic/   (mode structured, Pydantic + constrained decoding)
    extra/output/            (mode free, post-processing manual + no-thinking)

Cara pakai (dari folder experiment/):
    python extra/hitung_semua_extra.py
"""

import json
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent  # folder extra/

LABELS = ["non_porno", "percakapan_porno", "penyebar_konten_porno", "penjaja_seks"]
SLUGS = ["qwen3.5-9b", "ministral-3-8b", "sea-lion-v5-9b"]
SIMS = ["cosine", "dot", "euclidean", "manhattan"]

# Macro-F1 terbaik (mode structured) 5 model lama, dari output_pydantic/ringkasan_eksperimen3.md
OLD_BEST = {
    "Mistral-7B": 0.6928,
    "Llama-3.1-8B": 0.7256,
    "DeepSeek-7B": 0.4097,
    "Qwen2.5-7B": 0.7290,
    "SahabatAI-8B": 0.7329,
}


def load(path: Path):
    """Baca processed jsonl -> (y_true, y_pred, n_format_valid)."""
    y_true, y_pred, n_valid = [], [], 0
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        if d.get("label") is None or d.get("postprocessed_answer") is None:
            continue
        y_true.append(d["label"])
        y_pred.append(d["postprocessed_answer"])
        if d.get("format_valid"):
            n_valid += 1
    return y_true, y_pred, n_valid


def macro_f1(yt, yp):
    return f1_score(yt, yp, labels=LABELS, average="macro", zero_division=0)


def cfg_paths(slug):
    """(nama_config, path_structured, path_free) untuk satu model."""
    out = []
    out.append(("zero", f"zero_{slug}", f"zero_{slug}"))
    out.append(("few", f"few_{slug}", f"few_{slug}"))
    for sim in SIMS:
        out.append((f"bert_{sim}", f"few_bert_{sim}_{slug}", f"few_bert_{sim}_{slug}"))
    return out


def main():
    rows = []
    for slug in SLUGS:
        best_struct = -1.0
        best_struct_cfg = None
        for cfg, stem_s, stem_f in cfg_paths(slug):
            yt_s, yp_s, nv_s = load(ROOT / "output_pydantic" / f"{stem_s}_processed.jsonl")
            yt_f, yp_f, _ = load(ROOT / "output" / f"{stem_f}_processed.jsonl")
            m_s = macro_f1(yt_s, yp_s)
            m_f = macro_f1(yt_f, yp_f)
            acc_s = accuracy_score(yt_s, yp_s)
            fmt = nv_s / len(yt_s) if yt_s else 0.0
            rows.append({
                "model": slug, "cfg": cfg, "macro_struct": m_s, "macro_free": m_f,
                "delta": m_s - m_f, "acc_struct": acc_s, "format_valid": fmt,
            })
            if m_s > best_struct:
                best_struct = m_s
                best_struct_cfg = cfg
        print(f"{slug:15s} terbaik structured = {best_struct_cfg:12s} macro-F1 = {best_struct:.4f}")

    # ---------- Tabel 1: structured vs free ----------
    print("\n" + "=" * 90)
    print("TABEL 1 — Model EXTRA: structured (Pydantic) vs free (manual), macro-F1")
    print("=" * 90)
    hdr = f"{'model':15s} {'config':12s} {'structured':>11s} {'free':>11s} {'Δ':>9s} {'acc':>7s} {'format':>7s}"
    print(hdr)
    print("-" * 90)
    for r in rows:
        print(f"{r['model']:15s} {r['cfg']:12s} {r['macro_struct']:11.4f} {r['macro_free']:11.4f} "
              f"{r['delta']:+9.4f} {r['acc_struct']:7.4f} {r['format_valid']:7.2%}")

    # simpan CSV
    import csv
    csv_path = ROOT / "ringkasan_extra.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "config", "macro_structured", "macro_free", "delta", "accuracy_structured", "format_valid"])
        for r in rows:
            w.writerow([r["model"], r["cfg"], f"{r['macro_struct']:.4f}", f"{r['macro_free']:.4f}",
                        f"{r['delta']:.4f}", f"{r['acc_struct']:.4f}", f"{r['format_valid']:.4f}"])
    print(f"\nCSV tersimpan: extra/ringkasan_extra.csv")

    # ---------- Tabel 2: model baru vs model lama ----------
    print("\n" + "=" * 90)
    print("TABEL 2 — Perbandingan macro-F1 TERBAIK (mode structured)")
    print("=" * 90)
    print(f"{'model':22s} {'macro-F1 terbaik':>17s}")
    print("-" * 90)
    # model lama
    for name, val in sorted(OLD_BEST.items(), key=lambda kv: -kv[1]):
        print(f"{name:22s} {val:17.4f}")
    print("-" * 90)
    # model baru
    new_best = {}
    for slug in SLUGS:
        vals = [r["macro_struct"] for r in rows if r["model"] == slug]
        new_best[slug] = max(vals)
    for slug in sorted(new_best, key=lambda s: -new_best[s]):
        print(f"{slug:22s} {new_best[slug]:17.4f}   <-- BARU")
    print("-" * 90)


if __name__ == "__main__":
    main()
