"""
infer_extra.py
==============
Inferensi bulk untuk SATU run model EXTRA. Sama seperti llm_inference/main.py,
tetapi memakai load_extra_model() (mendukung model multimodal seperti Ministral-3).

Mendukung dua mode output (sama seperti main.py):
    --output_mode structured : JSON Pydantic + constrained decoding
    --output_mode free       : teks bebas (max_new_tokens=15), untuk post-processing manual

Hasil ditulis inkremental ke file .part lalu di-rename saat selesai (resume aman).
"""

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from extra.load_extra import load_extra_model  # noqa: E402
from extra.no_thinking import collect_blocked_ids, generate_answer_no_think  # noqa: E402
from llm_inference.io_utils import read_input  # noqa: E402
from llm_inference.model_utils import generate_answer_structured  # noqa: E402
from llm_inference.prompts import (  # noqa: E402
    build_few_shot_prompt,
    build_few_shot_prompt_structured,
    build_zero_shot_prompt,
    build_zero_shot_prompt_structured,
)
from llm_inference.schema import parse_output  # noqa: E402


def _build_prompt(record, prompt_type, num_examples, output_mode):
    inp = [record.get("idx"), record["text"], record.get("label")]
    structured = output_mode == "structured"
    if prompt_type == "zero":
        if structured:
            return build_zero_shot_prompt_structured(inp)
        return build_zero_shot_prompt(inp)
    if structured:
        return build_few_shot_prompt_structured(inp, record.get("examples", {}), num_examples)
    return build_few_shot_prompt(inp, record.get("examples", {}), num_examples)


def run(input_file, output_file, prompt_type, num_examples, model_name,
        device="cuda", output_mode="structured"):
    print(f">>> {model_name} | {prompt_type}-shot | {output_mode} | {device}")
    model, tokenizer = load_extra_model(model_name, "", device, "bfloat16")
    blocked_ids = collect_blocked_ids(tokenizer) if output_mode == "free" else None
    if output_mode == "free":
        print(f"  [no-thinking] token diblokir: {blocked_ids}")

    records = read_input(input_file)
    total = len(records)

    part = output_file + ".part"
    start = 0
    if os.path.exists(part):
        start = sum(1 for _ in open(part, encoding="utf-8"))
        print(f"[resume] lanjut dari record ke-{start + 1}")

    os.makedirs(os.path.dirname(part) or ".", exist_ok=True)
    with open(part, "a", encoding="utf-8") as f:
        for i in range(start, total):
            r = records[i]
            prompt = _build_prompt(r, prompt_type, num_examples, output_mode)
            try:
                if output_mode == "structured":
                    ans = generate_answer_structured(prompt, tokenizer, model, device)
                    parsed = parse_output(ans)
                    r["original_answer"] = ans
                    r["structured_label"] = parsed.label if parsed else None
                else:
                    r["original_answer"] = generate_answer_no_think(
                        prompt, tokenizer, model, device, max_new_tokens=15, blocked_ids=blocked_ids
                    )
            except Exception as e:  # noqa: BLE001
                print(f"[GAGAL] baris {i + 1}: {e}")
                r["original_answer"] = "failed_to_get_inference_result"
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            if (i + 1) % 100 == 0 or (i + 1) == total:
                print(f"  [progres] {i + 1}/{total}")

    os.replace(part, output_file)
    print(f"selesai: {output_file}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_file", required=True)
    ap.add_argument("--output_file", required=True)
    ap.add_argument("--prompt_type", choices=["zero", "few"], required=True)
    ap.add_argument("--num_examples", type=int, default=5)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output_mode", choices=["free", "structured"], default="structured")
    args = ap.parse_args()
    run(args.input_file, args.output_file, args.prompt_type, args.num_examples,
        args.model_name, args.device, args.output_mode)
