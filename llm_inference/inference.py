"""Bulk inference over a JSONL or CSV input."""

import json
import os
import time

from llm_inference.io_utils import read_input
from llm_inference.model_utils import (
    generate_answer,
    generate_answer_structured,
    load_model_tokenizer,
)
from llm_inference.prompts import (
    build_few_shot_prompt,
    build_few_shot_prompt_structured,
    build_zero_shot_prompt,
    build_zero_shot_prompt_structured,
)
from llm_inference.schema import parse_output
from trace import trace_input, trace_output, trace_running, trace_start


def _build_prompt(record, prompt_type, num_examples, output_mode="free"):
    list_inference_input = [record.get("idx"), record["text"], record.get("label")]

    structured = output_mode == "structured"
    if prompt_type == "zero":
        builder = build_zero_shot_prompt_structured if structured else build_zero_shot_prompt
        return builder(list_inference_input)
    elif prompt_type == "few":
        builder = build_few_shot_prompt_structured if structured else build_few_shot_prompt
        return builder(list_inference_input, record.get("examples", {}), num_examples)
    else:
        raise ValueError(f"Unknown prompt_type: {prompt_type!r} (choose 'zero' or 'few')")


def run_bulk_inference(
    input_file_path,
    output_file_path,
    prompt_type,
    num_examples,
    model_name,
    device,
    hf_token,
    dtype,
    max_new_tokens,
    return_scores,
    verbose,
    output_mode="free",
    limit=0,
):
    trace_start("inference", "run_bulk_inference")
    trace_input(
        f"input={input_file_path}, prompt_type={prompt_type}, "
        f"model={model_name}, device={device}, dtype={dtype}, output_mode={output_mode}"
    )
    if output_mode not in ("free", "structured"):
        raise ValueError(f"Unknown output_mode: {output_mode!r} (choose 'free' or 'structured')")

    print(
        f"\n>>> LLM: {model_name} | MODE: {prompt_type}-shot | OUTPUT: {output_mode} | "
        f"DEVICE: {device} | max_new_tokens: "
        f"{'auto (constrained)' if output_mode == 'structured' else max_new_tokens}"
    )
    if verbose:
        print(f"Loading model and tokenizer: {model_name} (device={device}, dtype={dtype})")
    model, tokenizer = load_model_tokenizer(model_name, hf_token, device, dtype)

    records = read_input(input_file_path)
    if limit and limit > 0:
        records = records[:limit]
        print(f"[limit] processing only the first {len(records)} records")
    total = len(records)
    print(f"Total records to process: {total}")

    part_path = output_file_path + ".part"
    start_idx = 0
    if os.path.exists(part_path):
        with open(part_path, "r", encoding="utf-8") as pf:
            start_idx = sum(1 for _ in pf)
        print(f"[resume] {start_idx}/{total} records done; continuing from record {start_idx + 1}")

    os.makedirs(os.path.dirname(part_path) or ".", exist_ok=True)
    part_f = open(part_path, "a", encoding="utf-8")
    start_time = time.time()
    try:
        for i in range(start_idx, total):
            record = records[i]
            prompt = _build_prompt(record, prompt_type, num_examples, output_mode)

            if i == start_idx:
                prompt_func = (
                    "build_zero_shot_prompt" if prompt_type == "zero"
                    else "build_few_shot_prompt"
                ) + ("_structured" if output_mode == "structured" else "")
                trace_start("prompts", prompt_func)
                trace_input(record["text"])
                trace_running()
                trace_output(prompt)

            try:
                if output_mode == "structured":
                    result = generate_answer_structured(
                        prompt, tokenizer, model, device, return_scores
                    )
                else:
                    result = generate_answer(
                        prompt, tokenizer, model, device, max_new_tokens, return_scores
                    )
                if return_scores:
                    answer, subtokens, scores = result
                    record["original_answer"] = answer
                    record["list_subtoken"] = subtokens
                    record["list_subtoken_score"] = scores
                else:
                    record["original_answer"] = result
                if output_mode == "structured":
                    parsed = parse_output(record["original_answer"])
                    record["structured_label"] = parsed.label if parsed else None
            except Exception as e:
                if verbose:
                    print(f"[FAILED] record {i + 1}: {e}")
                record["original_answer"] = "failed_to_get_inference_result"

            part_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            part_f.flush()

            if i == start_idx:
                trace_start("model_utils", "generate_answer")
                trace_input(
                    f"raw prompt (no chat template), output_mode={output_mode}, "
                    f"greedy (do_sample=False)"
                )
                trace_running()
                trace_output(record["original_answer"])

            if verbose or (i + 1) % 100 == 0 or (i + 1) == total:
                elapsed = time.time() - start_time
                print(f"  [progress] {i + 1}/{total} records ({elapsed:.2f}s)")
    finally:
        part_f.close()

    os.replace(part_path, output_file_path)
    print(f"Inference done. Results saved to: {output_file_path}")

    print("\n" + "=" * 64)
    print("TOP 10 INFERENCE RESULTS (first 10 records)")
    print("=" * 64)
    for r in records[:10]:
        teks = (r.get("text") or "").replace("\n", " ")[:70]
        print(
            f"[{r.get('idx', '?')}] label={r.get('label', '-')} "
            f"| model_answer={r.get('original_answer', '-')}"
        )
        print(f"     text: {teks}")
