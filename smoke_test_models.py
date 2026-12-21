"""Smoke test: load every model and generate a short answer."""

import argparse
import gc
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from config import DEFAULT_DEVICE, DEFAULT_DTYPE, MODEL_LIST
from llm_inference.model_utils import generate_answer, load_model_tokenizer


def _vram_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return sum(torch.cuda.memory_allocated(i) / 1e9 for i in range(torch.cuda.device_count()))


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test all models (load + generate).")
    parser.add_argument("--device", type=str, default=DEFAULT_DEVICE)
    parser.add_argument("--dtype", type=str, default=DEFAULT_DTYPE)
    parser.add_argument("--hf_token", type=str, default=os.environ.get("HF_TOKEN", ""))
    parser.add_argument("--prompt", type=str, default="Sebutkan satu kata dalam bahasa Indonesia.")
    parser.add_argument("--max_new_tokens", type=int, default=8)
    args = parser.parse_args()

    print(f"device={args.device} | dtype={args.dtype} | max_new_tokens={args.max_new_tokens}")
    if torch.cuda.is_available():
        print(f"CUDA available: {torch.cuda.device_count()} GPU(s)")
    else:
        print("CUDA NOT available (models will load on CPU)")

    hasil = []
    for i, model_name in enumerate(MODEL_LIST, 1):
        print(f"\n=== [{i}/{len(MODEL_LIST)}] {model_name} ===")
        model = tokenizer = None
        try:
            model, tokenizer = load_model_tokenizer(
                model_name, args.hf_token, args.device, args.dtype
            )
            answer = generate_answer(
                args.prompt, tokenizer, model, args.device,
                max_new_tokens=args.max_new_tokens, return_scores=False,
            )
            print(f"  OK     -> answer: {answer.strip()[:80]!r}")
            print(f"  VRAM used: {_vram_gb():.2f} GB")
            hasil.append((model_name, True, ""))
        except Exception as e:
            print(f"  FAILED -> {type(e).__name__}: {e}")
            hasil.append((model_name, False, str(e)))
        finally:
            del model, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for model_name, ok, err in hasil:
        status = "OK" if ok else "FAILED"
        line = f"  [{status}] {model_name}"
        if not ok:
            line += f"  -> {err}"
        print(line)
    n_ok = sum(1 for _, ok, _ in hasil if ok)
    print(f"\n{n_ok}/{len(hasil)} models ran successfully.")


if __name__ == "__main__":
    main()
