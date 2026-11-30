"""
ringkasan_eksperimen3.py
========================
Ringkasan metrik Eksperimen 3 (output terstruktur Pydantic + constrained decoding),
sekaligus PERBANDINGAN dengan Eksperimen 1 & 2 (output teks bebas).

Membaca semua file *_processed.jsonl hasil evaluate.py (mode structured), lalu untuk
tiap file menghitung: format validity rate, accuracy, macro-F1, weighted-F1, F1 per
kelas. Bila file dengan NAMA YANG SAMA ditemukan di folder baseline (hasil
Eksperimen 1 & 2), Macro-F1 baseline & selisihnya (delta) ikut ditampilkan.

Cara pakai (dari folder experiment/):
    python post_processing/ringkasan_eksperimen3.py \
        --dir output_pydantic \
        --baseline_dirs hasil-eksperimen-1 hasil-eksperimen-2

Output: <dir>/ringkasan_eksperimen3.csv dan <dir>/ringkasan_eksperimen3.md
"""

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import LABELS  # noqa: E402

# slug nama file -> nama tampilan (urutan tabel)
MODELS = {
    "mistral-7b": "Mistral-7B",
    "deepseek-7b": "DeepSeek-7B",
    "llama-3.1-8b": "Llama-3.1-8B",
    "qwen2.5-7b": "Qwen2.5-7B",
    "sahabatai-8b": "SahabatAI-8B",
}

# few_bert_<sim>_<slug> | zero_<slug> | few_<slug>
NAME_RE = re.compile(r"^(?:(few_bert)_(cosine|dot|euclidean|manhattan)|(zero|few))_(.+)_processed\.jsonl$")


def load(path):
    y_true, y_pred, n_valid = [], [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("label") is None or obj.get("postprocessed_answer") is None:
                continue
            y_true.append(obj["label"])
            y_pred.append(obj["postprocessed_answer"])
            # format_valid hanya ada di mode structured; di mode free dianggap None.
            if obj.get("format_valid"):
                n_valid += 1
    return y_true, y_pred, n_valid


def metrics(y_true, y_pred):
    # labels=LABELS: prediksi "invalid_format" otomatis dihitung salah, tanpa
    # membuat kunci "accuracy" hilang seperti pada classification_report.
    per_class = f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0),
        **{f"f1_{lbl}": v for lbl, v in zip(LABELS, per_class)},
    }


def find_baseline(filename, baseline_dirs):
    for d in baseline_dirs:
        for root, _, files in os.walk(d):
            if filename in files:
                return os.path.join(root, filename)
    return None


def main():
    ap = argparse.ArgumentParser(description="Ringkasan Eksperimen 3 + perbandingan dengan Eksperimen 1 & 2.")
    ap.add_argument("--dir", default="output_pydantic", help="Folder hasil Eksperimen 3.")
    ap.add_argument("--baseline_dirs", nargs="*", default=["hasil-eksperimen-1", "hasil-eksperimen-2", "output"],
                    help="Folder hasil Eksperimen 1 & 2 (dicari rekursif berdasarkan nama file).")
    args = ap.parse_args()

    rows = []
    for fn in sorted(os.listdir(args.dir)):
        m = NAME_RE.match(fn)
        if not m:
            continue
        if m.group(1):
            mode, sim = "few-shot SBERT", m.group(2)
        else:
            mode, sim = ("zero-shot" if m.group(3) == "zero" else "few-shot random"), "-"
        slug = m.group(4)

        y_true, y_pred, n_valid = load(os.path.join(args.dir, fn))
        if not y_true:
            continue
        row = {"model": MODELS.get(slug, slug), "mode": mode, "similarity": sim,
               "n": len(y_true), "format_valid": n_valid / len(y_true)}
        row.update(metrics(y_true, y_pred))

        base_path = find_baseline(fn, args.baseline_dirs)
        if base_path:
            bt, bp, _ = load(base_path)
            row["macro_f1_baseline"] = metrics(bt, bp)["macro_f1"]
            row["delta_macro_f1"] = row["macro_f1"] - row["macro_f1_baseline"]
        else:
            row["macro_f1_baseline"] = row["delta_macro_f1"] = None
        row["_order"] = (list(MODELS).index(slug) if slug in MODELS else 99, mode, sim)
        rows.append(row)

    if not rows:
        print(f"Tidak ada file *_processed.jsonl di {args.dir}")
        return
    rows.sort(key=lambda r: r["_order"])

    cols = ["model", "mode", "similarity", "n", "format_valid", "accuracy", "macro_f1",
            "macro_f1_baseline", "delta_macro_f1", "weighted_f1"] + [f"f1_{l}" for l in LABELS]

    def fmt(v):
        if v is None:
            return "-"
        if isinstance(v, float):
            return f"{v:.4f}"
        return str(v)

    csv_path = os.path.join(args.dir, "ringkasan_eksperimen3.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([fmt(r[c]) for c in cols])

    md_path = os.path.join(args.dir, "ringkasan_eksperimen3.md")
    head = ["Model", "Mode", "Similarity", "Format valid", "Accuracy", "Macro-F1",
            "Macro-F1 teks bebas (Eksp. 1/2)", "Δ Macro-F1", "Weighted-F1"] + [f"F1 {l}" for l in LABELS]
    keys = ["model", "mode", "similarity", "format_valid", "accuracy", "macro_f1",
            "macro_f1_baseline", "delta_macro_f1", "weighted_f1"] + [f"f1_{l}" for l in LABELS]
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Ringkasan Eksperimen 3 — Output terstruktur (Pydantic + constrained decoding)\n\n")
        f.write("Δ Macro-F1 = Macro-F1 Eksperimen 3 − Macro-F1 teks bebas (Eksperimen 1/2) "
                "pada model, mode, dan contoh few-shot yang sama.\n\n")
        f.write("| " + " | ".join(head) + " |\n")
        f.write("|" + "---|" * len(head) + "\n")
        for r in rows:
            cells = []
            for k in keys:
                v = r[k]
                if k == "format_valid":
                    cells.append(f"{v:.2%}")
                elif k == "delta_macro_f1" and v is not None:
                    cells.append(f"{v:+.4f}")
                else:
                    cells.append(fmt(v))
            f.write("| " + " | ".join(cells) + " |\n")

    print(f"Ringkasan ditulis ke:\n  {csv_path}\n  {md_path}")
    print(open(md_path, encoding="utf-8").read())


if __name__ == "__main__":
    main()
