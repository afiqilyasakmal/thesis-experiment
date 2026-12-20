"""Generate few-shot examples by Sentence-BERT semantic similarity."""

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, SimilarityFunction

from config import LABELS, TEST_FILE, TRAIN_FILE
from trace import trace_input, trace_output, trace_running, trace_start

SIM_FUNCTIONS = {
    "cosine": SimilarityFunction.COSINE,
    "dot": SimilarityFunction.DOT_PRODUCT,
    "euclidean": SimilarityFunction.EUCLIDEAN,
    "manhattan": SimilarityFunction.MANHATTAN,
}


def generate_examples_bert(
    train_file,
    test_file,
    num_examples,
    output_file,
    bert_model="indobenchmark/indobert-large-p2",
    sim_function="cosine",
    drop_duplicate_text=True,
):
    if sim_function not in SIM_FUNCTIONS:
        raise ValueError(
            f"Unknown sim_function {sim_function!r}. Choose one of {sorted(SIM_FUNCTIONS)}."
        )

    train_df = pd.read_csv(train_file)
    test_df = pd.read_csv(test_file)

    examples_per_label = {}
    for label in LABELS:
        subset = train_df[train_df["labels"] == label].reset_index(drop=True)
        if drop_duplicate_text:
            subset = subset.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
        examples_per_label[label] = subset

    for label in LABELS:
        if len(examples_per_label[label]) < num_examples:
            raise ValueError(
                f"Label {label!r} only has {len(examples_per_label[label])} examples "
                f"in train, but num_examples={num_examples}."
            )

    trace_start("generate_examples_bert", "generate_examples_bert")
    trace_input(
        f"train_file={train_file} ({len(train_df)} rows), "
        f"test_file={test_file} ({len(test_df)} rows), "
        f"num_examples={num_examples}, sim_function={sim_function}, "
        f"bert_model={bert_model}, drop_duplicate_text={drop_duplicate_text}"
    )
    trace_running()

    print(f"Loading SentenceTransformer: {bert_model} (sim_function={sim_function})")
    model = SentenceTransformer(bert_model, similarity_fn_name=SIM_FUNCTIONS[sim_function])

    test_texts = test_df["text"].tolist()
    print(f"Encoding {len(test_texts)} test instances...")
    test_embeddings = model.encode(test_texts, show_progress_bar=True)

    similarities = {}
    for label in LABELS:
        texts = examples_per_label[label]["text"].tolist()
        print(f"Encoding {len(texts)} '{label}' examples...")
        label_embeddings = model.encode(texts, show_progress_bar=True)
        similarities[label] = model.similarity(test_embeddings, label_embeddings).cpu().numpy()

    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)

    first_record = None
    with open(output_file, "w", encoding="utf-8") as f:
        for idx, (_, row) in enumerate(test_df.iterrows()):
            examples = {}
            for label in LABELS:
                sims = similarities[label][idx]
                # SentenceTransformer returns negated distances, so higher is always more similar.
                top_indices = np.argsort(sims)[-num_examples:][::-1]
                examples[label] = [
                    [
                        examples_per_label[label]["text"].iloc[i],
                        examples_per_label[label]["labels"].iloc[i],
                    ]
                    for i in top_indices
                ]

            record = {
                "idx": idx,
                "text": row["text"],
                "label": row["labels"],
                "examples": examples,
            }
            if first_record is None:
                first_record = record
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

            if (idx + 1) % 100 == 0:
                print(f"Processed {idx + 1}/{len(test_df)} instances")

    trace_output(
        f"{len(test_df)} records written to {output_file}; "
        f"sample: {json.dumps(first_record, ensure_ascii=False)}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate few-shot examples per label by Sentence-BERT similarity."
    )
    parser.add_argument("--train_file", type=str, default=TRAIN_FILE)
    parser.add_argument("--test_file", type=str, default=TEST_FILE)
    parser.add_argument("--num_examples", type=int, default=5)
    parser.add_argument("--output_file", type=str, default="dataset/test_with_example_bert.jsonl")
    parser.add_argument("--bert_model", type=str, default="indobenchmark/indobert-large-p2")
    parser.add_argument("--sim_function", type=str, default="cosine", choices=sorted(SIM_FUNCTIONS))
    parser.add_argument(
        "--drop_duplicate_text",
        type=lambda s: s.lower() in ("1", "true", "yes"),
        default=True,
    )
    args = parser.parse_args()

    generate_examples_bert(
        train_file=args.train_file,
        test_file=args.test_file,
        num_examples=args.num_examples,
        output_file=args.output_file,
        bert_model=args.bert_model,
        sim_function=args.sim_function,
        drop_duplicate_text=args.drop_duplicate_text,
    )
