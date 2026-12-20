"""
hitung_semua.py
===============
Menghitung SELURUH uji signifikansi untuk skripsi, dari file hasil yang sudah ada:

  (1) Wilcoxon signed-rank (agregat macro-F1)  -> U1 zero vs few, U2 acak vs kemiripan,
      U3 manual vs Pydantic.
  (2) McNemar (level instance, 2.044 twit)     -> RM1a, RM1b, RM2, per pasangan.
  (3) Friedman (antar 4 fungsi kemiripan)      -> manual & Pydantic, + post-hoc Wilcoxon.

Semua metrik dihitung ulang langsung dari file *_processed.jsonl (bukan dari
ringkasan_f1.csv), supaya hasilnya reproducible dan konsisten untuk ketiga uji.

Cara pakai (dari folder experiment/):
    python uji-signifikansi/hitung_semua.py
"""

import json
import os
from collections import OrderedDict

import numpy as np
from scipy import stats
from sklearn.metrics import f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # folder experiment/

LABELS = ["non_porno", "percakapan_porno", "penyebar_konten_porno", "penjaja_seks"]
SIMS = ["cosine", "dot", "euclidean", "manhattan"]
SLUGS = ["mistral-7b", "llama-3.1-8b", "deepseek-7b", "qwen2.5-7b", "sahabatai-8b"]
# subfolder hasil-eksperimen-2/<nama> untuk tiap slug
EKS2_SUBFOLDER = {
    "mistral-7b": "mistral",
    "llama-3.1-8b": "llama",
    "deepseek-7b": "deepseek",
    "qwen2.5-7b": "qwen",
    "sahabatai-8b": "sahabatai",
}
ALPHA = 0.05


def load(path):
    """Baca file processed JSONL -> (y_true, y_pred, {idx: correct})."""
    y_true, y_pred, correct = [], [], {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("label") is None or d.get("postprocessed_answer") is None:
                continue
            y_true.append(d["label"])
            y_pred.append(d["postprocessed_answer"])
            correct[d["idx"]] = (d["postprocessed_answer"] == d["label"])
    return y_true, y_pred, correct


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)


def p_manual(slug, kind, sim=None):
    """Path file manual (Eksperimen 1/2)."""
    if kind == "zero":
        return os.path.join(ROOT, "hasil-eksperimen-1", f"zero_{slug}_processed.jsonl")
    if kind == "few":
        return os.path.join(ROOT, "hasil-eksperimen-1", f"few_{slug}_processed.jsonl")
    # few_bert
    return os.path.join(ROOT, "hasil-eksperimen-2", EKS2_SUBFOLDER[slug],
                        f"few_bert_{sim}_{slug}_processed.jsonl")


def p_pydantic(slug, kind, sim=None):
    """Path file Pydantic (Eksperimen 3)."""
    if kind == "zero":
        return os.path.join(ROOT, "output_pydantic", f"zero_{slug}_processed.jsonl")
    if kind == "few":
        return os.path.join(ROOT, "output_pydantic", f"few_{slug}_processed.jsonl")
    return os.path.join(ROOT, "output_pydantic", f"few_bert_{sim}_{slug}_processed.jsonl")


def wilcoxon_report(name, pairs):
    """pairs: list of (label, a, b) -> uji wilcoxon signed-rank b vs a (d = b - a)."""
    a = np.array([x[1] for x in pairs], dtype=float)
    b = np.array([x[2] for x in pairs], dtype=float)
    d = b - a
    nz = d[d != 0]
    r = stats.rankdata(np.abs(nz))
    w_plus = float(r[nz > 0].sum()) if (nz > 0).any() else 0.0
    w_minus = float(r[nz < 0].sum()) if (nz < 0).any() else 0.0
    T = min(w_plus, w_minus)
    try:
        res = stats.wilcoxon(a, b, alternative="two-sided", method="exact")
        p, meth = res.pvalue, "eksak"
    except Exception:
        res = stats.wilcoxon(a, b, alternative="two-sided", method="auto")
        p, meth = res.pvalue, "pendekatan normal"
    n_up = int((d > 0).sum())
    n_down = int((d < 0).sum())
    print(f"\n[{name}]  n={len(pairs)}  naik={n_up}  turun={n_down}")
    print(f"  W+ = {w_plus:.1f}   W- = {w_minus:.1f}   T = {T:.1f}   p = {p:.6g}  ({meth})")
    sig = p < ALPHA
    print(f"  -> {'SIGNIFIKAN' if sig else 'TIDAK SIGNIFIKAN'} (alpha=0.05)")
    return p, sig


def mcnemar(a_correct, b_correct, common_idx):
    """McNemar pada instans yang sama; a=baseline, b=pembanding.
    b_count = a salah & b benar; c_count = a benar & b salah."""
    b_count = c_count = 0
    for idx in common_idx:
        ac = a_correct[idx]
        bc = b_correct[idx]
        if ac and not bc:
            c_count += 1
        elif not ac and bc:
            b_count += 1
    total_disc = b_count + c_count
    if total_disc == 0:
        return b_count, c_count, 1.0
    # eksak: uji binomial dua sisi pada pasangan diskordan
    p = stats.binomtest(min(b_count, c_count), total_disc, 0.5).pvalue
    return b_count, c_count, p


def run_mcnemar(name, pairs):
    """pairs: list of (label, file_a, file_b). a=baseline, b=pembanding."""
    print(f"\n=== McNemar: {name} ===")
    n_sig = 0
    tot_b = tot_c = 0
    for label, fa, fb in pairs:
        ya, pa, ca = load(fa)
        yb, pb, cb = load(fb)
        common = set(ca) & set(cb)
        b, c, p = mcnemar(ca, cb, common)
        tot_b += b
        tot_c += c
        mark = "  <-- signifikan" if p < ALPHA else ""
        if p < ALPHA:
            n_sig += 1
        print(f"  {label:32s} b={b:5d} c={c:5d}  p={p:.6g}{mark}")
    print(f"  Jumlah signifikan: {n_sig}/{len(pairs)}")
    print(f"  Total diskordan (b, a-salah-b-benar) = {tot_b}; (c, a-benar-b-salah) = {tot_c}")
    # uji binomial gabungan (CATATAN: instans dipakai ulang antar-pasangan -> indikatif saja)
    if tot_b + tot_c > 0:
        p_pool = stats.binomtest(min(tot_b, tot_c), tot_b + tot_c, 0.5).pvalue
        print(f"  [indikatif] binomial gabungan: p={p_pool:.6g}")
    return n_sig


def main():
    # ------------------------------------------------------------------
    # Kumpulkan semua macro-F1 (dihitung dari file)
    # ------------------------------------------------------------------
    manual = {}   # (kind, sim|None, slug) -> macro_f1
    pyd = {}
    print("Menghitung macro-F1 dari file processed ...")
    for slug in SLUGS:
        for kind in ("zero", "few"):
            yt, yp, _ = load(p_manual(slug, kind))
            manual[(kind, None, slug)] = macro_f1(yt, yp)
            yt, yp, _ = load(p_pydantic(slug, kind))
            pyd[(kind, None, slug)] = macro_f1(yt, yp)
        for sim in SIMS:
            yt, yp, _ = load(p_manual(slug, "bert", sim))
            manual[("bert", sim, slug)] = macro_f1(yt, yp)
            yt, yp, _ = load(p_pydantic(slug, "bert", sim))
            pyd[("bert", sim, slug)] = macro_f1(yt, yp)

    # ------------------------------------------------------------------
    # (1) Wilcoxon signed-rank
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("BAGIAN 1 — WILCOXON SIGNED-RANK (agregat macro-F1)")
    print("=" * 70)

    # U1: zero vs few (manual), n=25
    u1 = []
    for slug in SLUGS:
        z = manual[("zero", None, slug)]
        u1.append((f"{slug} random", z, manual[("few", None, slug)]))
        for sim in SIMS:
            u1.append((f"{slug} {sim}", z, manual[("bert", sim, slug)]))
    wilcoxon_report("U1 — zero-shot vs few-shot (manual)", u1)

    # U2: acak vs kemiripan (manual), n=20
    u2 = []
    for slug in SLUGS:
        rnd = manual[("few", None, slug)]
        for sim in SIMS:
            u2.append((f"{slug} {sim}", rnd, manual[("bert", sim, slug)]))
    wilcoxon_report("U2 — contoh acak vs kemiripan (manual)", u2)

    # U3: manual vs Pydantic, n=30
    u3 = []
    for slug in SLUGS:
        u3.append((f"{slug} zero", manual[("zero", None, slug)], pyd[("zero", None, slug)]))
        u3.append((f"{slug} random", manual[("few", None, slug)], pyd[("few", None, slug)]))
        for sim in SIMS:
            u3.append((f"{slug} {sim}", manual[("bert", sim, slug)], pyd[("bert", sim, slug)]))
    wilcoxon_report("U3 — manual vs Pydantic", u3)

    # ------------------------------------------------------------------
    # (2) McNemar (level instance)
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("BAGIAN 2 — MCNEMAR (level instance, 2.044 twit)")
    print("b = baseline salah & pembanding benar; c = baseline benar & pembanding salah")
    print("=" * 70)

    # RM2: manual vs Pydantic (30 pasangan)
    rm2 = []
    for slug in SLUGS:
        rm2.append((f"{slug} zero", p_manual(slug, "zero"), p_pydantic(slug, "zero")))
        rm2.append((f"{slug} random", p_manual(slug, "few"), p_pydantic(slug, "few")))
        for sim in SIMS:
            rm2.append((f"{slug} {sim}", p_manual(slug, "bert", sim), p_pydantic(slug, "bert", sim)))
    run_mcnemar("RM2 — manual (baseline) vs Pydantic (pembanding)", rm2)

    # RM1a: zero vs few (manual), 25 pasangan
    rm1a = []
    for slug in SLUGS:
        rm1a.append((f"{slug} random", p_manual(slug, "zero"), p_manual(slug, "few")))
        for sim in SIMS:
            rm1a.append((f"{slug} {sim}", p_manual(slug, "zero"), p_manual(slug, "bert", sim)))
    run_mcnemar("RM1a — zero (baseline) vs few (pembanding), manual", rm1a)

    # RM1b: acak vs kemiripan (manual), 20 pasangan
    rm1b = []
    for slug in SLUGS:
        for sim in SIMS:
            rm1b.append((f"{slug} {sim}", p_manual(slug, "few"), p_manual(slug, "bert", sim)))
    run_mcnemar("RM1b — acak (baseline) vs kemiripan (pembanding), manual", rm1b)

    # ------------------------------------------------------------------
    # (3) Friedman (antar 4 similarity)
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("BAGIAN 3 — FRIEDMAN (antar 4 fungsi kemiripan)")
    print("=" * 70)

    for tag, store in (("manual (Eksp 2)", manual), ("Pydantic (Eksp 3)", pyd)):
        groups = []
        for sim in SIMS:
            groups.append([store[("bert", sim, slug)] for slug in SLUGS])
        stat, p = stats.friedmanchisquare(*groups)
        print(f"\n[{tag}] Friedman chi2={stat:.4f}  p={p:.6g}")
        print(f"  -> {'SIGNIFIKAN (minimal 1 similarity berbeda)' if p < ALPHA else 'TIDAK SIGNIFIKAN'}")
        if p < ALPHA:
            # post-hoc Wilcoxon antar pasangan similarity (n=5)
            print("  Post-hoc Wilcoxon (Bonferroni, alpha=0.05/6=0.0083):")
            bonf = ALPHA / 6
            for i in range(len(SIMS)):
                for j in range(i + 1, len(SIMS)):
                    try:
                        _, pij = stats.wilcoxon(groups[i], groups[j], method="exact")
                    except Exception:
                        _, pij = stats.wilcoxon(groups[i], groups[j], method="auto")
                    sig = pij < bonf
                    print(f"    {SIMS[i]:10s} vs {SIMS[j]:10s} p={pij:.6g}  {'sig' if sig else 'tidak'}")
        # nilai per similarity (untuk laporan)
        for sim in SIMS:
            vals = [store[("bert", sim, slug)] for slug in SLUGS]
            print(f"    {sim:10s} median={np.median(vals):.4f}  nilai={[round(v, 4) for v in vals]}")


if __name__ == "__main__":
    main()
