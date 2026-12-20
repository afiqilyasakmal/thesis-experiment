"""Generate random few-shot examples (five per label) for every test instance."""

import argparse
import json
import os
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from config import LABELS, TEST_FILE, TRAIN_FILE
from trace import trace_input, trace_output, trace_running, trace_start


def generate_examples(train_file, test_file, num_examples, output_file, seed=None):
    if seed is not None:
        random.seed(seed)

    train_df = pd.read_csv(train_file)
    test_df = pd.read_csv(test_file)

    examples_per_label = {}
    for label in LABELS:
        subset = train_df[train_df["labels"] == label]
        examples_per_label[label] = list(zip(subset["text"], subset["labels"]))

    for label in LABELS:
        if len(examples_per_label[label]) < num_examples:
            raise ValueError(
                f"Label {label!r} only has {len(examples_per_label[label])} examples "
                f"in train, but num_examples={num_examples}."
            )

    trace_start("generate_examples", "generate_examples")
    trace_input(
        f"train_file={train_file} ({len(train_df)} rows), "
        f"test_file={test_file} ({len(test_df)} rows), num_examples={num_examples}"
    )
    trace_running()

    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)

    first_record = None
    with open(output_file, "w", encoding="utf-8") as f:
        for idx, (_, row) in enumerate(test_df.iterrows()):
            examples = {}
            for label in LABELS:
                samples = random.sample(examples_per_label[label], num_examples)
                examples[label] = [list(pair) for pair in samples]

            record = {
                "idx": idx,
                "text": row["text"],
                "label": row["labels"],
                "examples": examples,
            }
            if first_record is None:
                first_record = record
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    trace_output(
        f"{len(test_df)} records written to {output_file}; "
        f"sample: {json.dumps(first_record, ensure_ascii=False)}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate random few-shot examples per label.")
    parser.add_argument("--train_file", type=str, default=TRAIN_FILE)
    parser.add_argument("--test_file", type=str, default=TEST_FILE)
    parser.add_argument("--num_examples", type=int, default=5)
    parser.add_argument("--output_file", type=str, default="dataset/test_with_example.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    generate_examples(
        train_file=args.train_file,
        test_file=args.test_file,
        num_examples=args.num_examples,
        output_file=args.output_file,
        seed=args.seed,
    )
