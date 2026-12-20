"""CLI entry point for LLM inference."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    DEFAULT_DEVICE,
    DEFAULT_DTYPE,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_MODEL_NAME,
    DEFAULT_NUM_EXAMPLES,
)
from llm_inference.inference import run_bulk_inference


def main():
    parser = argparse.ArgumentParser(
        description="4-label pornographic content classification on Indonesian tweets using LLMs."
    )
    parser.add_argument("--input_file_path", type=str, required=True)
    parser.add_argument("--output_file_path", type=str, required=True)
    parser.add_argument("--prompt_type", type=str, choices=["zero", "few"], required=True)
    parser.add_argument("--num_examples", type=int, default=DEFAULT_NUM_EXAMPLES)
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--device", type=str, default=DEFAULT_DEVICE)
    parser.add_argument("--hf_token", type=str, default="")
    parser.add_argument("--dtype", type=str, default=DEFAULT_DTYPE,
                        choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--max_new_tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--return_scores", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--output_mode", type=str, choices=["free", "structured"], default="free")
    parser.add_argument("--limit", type=int, default=0)

    args = parser.parse_args()

    run_bulk_inference(
        input_file_path=args.input_file_path,
        output_file_path=args.output_file_path,
        prompt_type=args.prompt_type,
        num_examples=args.num_examples,
        model_name=args.model_name,
        device=args.device,
        hf_token=args.hf_token,
        dtype=args.dtype,
        max_new_tokens=args.max_new_tokens,
        return_scores=args.return_scores,
        verbose=args.verbose,
        output_mode=args.output_mode,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
