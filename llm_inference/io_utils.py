"""JSONL and CSV read/write helpers."""

import json
import os

import pandas as pd

from trace import trace_input, trace_output, trace_running, trace_start


def read_jsonl(path: str) -> list:
    result = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                result.append(json.loads(line))
    return result


def read_csv_as_records(path: str) -> list:
    df = pd.read_csv(path)
    records = []
    for idx, (_, row) in enumerate(df.iterrows()):
        records.append({
            "idx": idx,
            "text": row["text"],
            "label": row["labels"],
        })
    return records


def read_input(path: str) -> list:
    trace_start("io_utils", "read_input")
    trace_input(path)
    if path.endswith((".jsonl", ".json")):
        result = read_jsonl(path)
    elif path.endswith(".csv"):
        result = read_csv_as_records(path)
    else:
        raise ValueError(
            f"Unsupported file format: {path!r}. Use .jsonl or .csv."
        )
    trace_output(f"{len(result)} records loaded from {path}")
    return result


def write_jsonl(data: list, path: str) -> None:
    trace_start("io_utils", "write_jsonl")
    trace_input(f"{len(data)} records -> {path}")
    trace_running()

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for obj in data:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    trace_output(f"{len(data)} records saved to {path}")


def get_jsonl_keys(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        first_line = f.readline()
        return list(json.loads(first_line).keys())
