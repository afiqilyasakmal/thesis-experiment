"""
run_extra.py
============
Orkestrasi full run Eksperimen 3 (structured) untuk model EXTRA:
2 model x 6 run (zero, few, cosine, dot, euclidean, manhattan) + evaluasi.
Hasil masuk ke extra/output_pydantic/.

Cara pakai (di dalam container, venv .env-extra aktif):
    python extra/run_extra.py
"""

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = Path(__file__).resolve().parent / "output_pydantic"

EXTRA_MODELS = [
    ("Qwen/Qwen3.5-9B", "qwen3.5-9b"),
    ("mistralai/Ministral-3-8B-Instruct-2512", "ministral-3-8b"),
]
SIMS = ["cosine", "dot", "euclidean", "manhattan"]


def run(cmd):
    print("\n$ " + " ".join(cmd))
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for repo, slug in EXTRA_MODELS:
        # (prompt_type, input_file, nama_output)
        jobs = [
            ("zero", "dataset/test.csv", f"zero_{slug}.jsonl"),
            ("few", "dataset/test_with_example.jsonl", f"few_{slug}.jsonl"),
        ]
        for sim in SIMS:
            jobs.append(("few", f"dataset/test_with_example_bert_{sim}.jsonl",
                         f"few_bert_{sim}_{slug}.jsonl"))

        for ptype, inp, out_name in jobs:
            out = OUT_DIR / out_name
            if not out.exists():
                run(["python", "extra/infer_extra.py",
                     "--input_file", inp,
                     "--output_file", str(out),
                     "--prompt_type", ptype,
                     "--num_examples", "5",
                     "--model_name", repo])
            stem = out.with_suffix("")
            run(["python", "post_processing/evaluate.py",
                 "--input_file", str(out),
                 "--output_jsonl", str(stem) + "_processed.jsonl",
                 "--output_csv", str(stem) + "_report.csv",
                 "--prompt_type", ptype,
                 "--model_name", repo,
                 "--output_mode", "structured"])

    print(f"\nSELESAI. Hasil di {OUT_DIR}")


if __name__ == "__main__":
    main()
