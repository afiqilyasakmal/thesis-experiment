"""Map model answers to labels and compute classification metrics."""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from config import LABELS
from llm_inference.schema import parse_output
from trace import trace_input, trace_output, trace_running, trace_start

_NEGATION_MARKERS = [
    "non_porno", "non porno", "nonporno",
    "bukan porno", "tidak porno",
    "non pornografi", "bukan pornografi", "tidak pornografi",
    "non prostitusi", "bukan prostitusi", "tidak prostitusi",
]

_PENYEBAR_MARKERS = ["penyebar", "menyebar", "sebar"]

_PENJAJA_MARKERS = ["penjaja", "jasa seks", "prostitusi", "pelacur", "lonte", "psk"]


def normalize_answer(raw_answer):
    text = (raw_answer or "").strip().lower()

    if text in LABELS:
        return text

    if any(marker in text for marker in _NEGATION_MARKERS):
        return "non_porno"

    if any(marker in text for marker in _PENYEBAR_MARKERS):
        return "penyebar_konten_porno"

    if any(marker in text for marker in _PENJAJA_MARKERS):
        return "penjaja_seks"

    if "percakapan" in text or "porno" in text or "pornografi" in text:
        return "percakapan_porno"

    return "non_porno"


INVALID_LABEL = "invalid_format"


def structured_answer(raw_answer):
    parsed = parse_output(raw_answer)
    if parsed is None:
        return INVALID_LABEL, False
    return parsed.label, True


def evaluate(input_file, output_jsonl, output_csv, prompt_type="", model_name="", output_mode="free"):
    if prompt_type and model_name:
        title = f"{prompt_type} shot: {model_name}"
        if output_mode == "structured":
            title += " (structured)"
    elif model_name:
        title = model_name
    else:
        title = "Confusion Matrix (4 label)"

    trace_start("evaluate", "evaluate")
    trace_input(f"input_file={input_file}, title={title!r}")
    trace_running()

    records = []
    missing_count = 0
    first_record = True

    with open(input_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            obj = json.loads(line)

            if "original_answer" not in obj or "label" not in obj:
                missing_count += 1
                continue

            if output_mode == "structured":
                predicted, format_valid = structured_answer(obj.get("original_answer"))
                obj["format_valid"] = format_valid
            else:
                predicted = normalize_answer(obj.get("original_answer"))

            if first_record:
                first_record = False
                trace_start("evaluate", "normalize_answer")
                trace_input(obj.get("original_answer"))
                trace_running()
                trace_output(predicted)

            obj["postprocessed_answer"] = predicted
            records.append(obj)

    os.makedirs(os.path.dirname(output_jsonl) or ".", exist_ok=True)
    with open(output_jsonl, "w", encoding="utf-8") as f:
        for obj in records:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "original_answer", "postprocessed_answer", "label"])
        for obj in records:
            writer.writerow([
                obj.get("text", ""),
                obj.get("original_answer", ""),
                obj.get("postprocessed_answer", "UNPROCESSABLE"),
                obj.get("label", ""),
            ])

    trace_output(
        f"cleaned results -> {output_jsonl}; report -> {output_csv}; "
        f"{missing_count} missing fields"
    )

    y_true, y_pred = [], []
    for obj in records:
        if obj.get("postprocessed_answer") is not None and obj.get("label") is not None:
            y_true.append(obj["label"])
            y_pred.append(obj["postprocessed_answer"])

    print(f"\n--- Processing Summary ---")
    print(f"Total records processed: {len(records)}")
    print(f"Missing fields: {missing_count}")
    if output_mode == "structured" and records:
        n_valid = sum(1 for obj in records if obj.get("format_valid"))
        print(f"Format valid (Pydantic): {n_valid}/{len(records)} "
              f"({n_valid / len(records):.2%})")

    if not y_true:
        print("No data to evaluate.")
        return

    print("\n" + "=" * 60)
    print(f"EVALUATION — {title}")
    print("=" * 60)
    print("\n--- Classification Report ---")
    print(classification_report(y_true, y_pred, labels=LABELS, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=LABELS, yticklabels=LABELS)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()

    cm_path = os.path.splitext(output_csv)[0] + "_confusion_matrix.png"
    plt.savefig(cm_path)
    plt.close()
    print(f"Confusion matrix saved to: {cm_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Map LLM answers to labels and evaluate.")
    parser.add_argument("--input_file", type=str, required=True)
    parser.add_argument("--output_jsonl", type=str, required=True)
    parser.add_argument("--output_csv", type=str, required=True)
    parser.add_argument("--prompt_type", type=str, choices=["zero", "few"], default="")
    parser.add_argument("--model_name", type=str, default="")
    parser.add_argument("--output_mode", type=str, choices=["free", "structured"], default="free")
    args = parser.parse_args()

    evaluate(
        args.input_file,
        args.output_jsonl,
        args.output_csv,
        prompt_type=args.prompt_type,
        model_name=args.model_name,
        output_mode=args.output_mode,
    )
