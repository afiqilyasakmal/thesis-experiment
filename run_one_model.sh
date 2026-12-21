#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"

HF_TOKEN="${HF_TOKEN:-}"
DEVICE="${DEVICE:-cuda}"
NUM_EXAMPLES="${NUM_EXAMPLES:-5}"
SEED="${SEED:-42}"
FORCE="${FORCE:-0}"

OUTPUT_MODE="${OUTPUT_MODE:-free}"
case "$OUTPUT_MODE" in
  free)       DEFAULT_OUT_DIR="output" ;;
  structured) DEFAULT_OUT_DIR="output_pydantic" ;;
  *) echo "OUTPUT_MODE must be 'free' or 'structured' (got: $OUTPUT_MODE)" >&2; exit 2 ;;
esac
OUT_DIR="${OUT_DIR:-$DEFAULT_OUT_DIR}"
DRY_RUN="${DRY_RUN:-0}"
STOP_ON_ERROR="${STOP_ON_ERROR:-0}"

TEST_CSV="dataset/test.csv"
TRAIN_CSV="dataset/train.csv"
EXAMPLES_JSONL="dataset/test_with_example.jsonl"

GATED_REPO="meta-llama/Llama-3.1-8B-Instruct"

ENTRY="${1:-${MODEL:-}}"
if [ -z "$ENTRY" ]; then
  echo "Usage: $0 \"<repo>:<slug>\"" >&2
  echo "Example: $0 \"Qwen/Qwen2.5-7B-Instruct:qwen2.5-7b\"" >&2
  exit 2
fi
repo="${ENTRY%%:*}"
slug="${ENTRY##*:}"

log()  { printf '\n\033[1;34m=== %s ===\033[0m\n' "$1"; }
FAILED=()

run() {
  local desc="$1"; shift
  if [ "$DRY_RUN" = "1" ]; then printf '  [dry-run] %s\n' "$*"; return 0; fi
  log "$desc"
  printf '  $ %s\n' "$*"
  if "$@"; then return 0; fi
  printf '\033[1;31m  !! FAILED: %s\033[0m\n' "$desc" >&2
  FAILED+=("$desc")
  if [ "$STOP_ON_ERROR" = "1" ]; then exit 1; fi
  return 1
}

step() {
  local out="$1" desc="$2"; shift 2
  if [ -f "$out" ] && [ "$FORCE" != "1" ]; then
    printf '  [skip] already exists: %s\n' "$out"
    return 0
  fi
  run "$desc" "$@"
}

mkdir -p "$OUT_DIR"

printf '\033[1;32mrun_one_model.sh\033[0m — model=%s (slug=%s), device=%s, num_examples=%s, output_mode=%s, out_dir=%s\n' \
  "$repo" "$slug" "$DEVICE" "$NUM_EXAMPLES" "$OUTPUT_MODE" "$OUT_DIR"

step "$EXAMPLES_JSONL" "generate random few-shot examples" \
  python get_example/generate_examples.py \
    --train_file "$TRAIN_CSV" --test_file "$TEST_CSV" \
    --num_examples "$NUM_EXAMPLES" --output_file "$EXAMPLES_JSONL" --seed "$SEED"

run_infer() {
  local ptype="$1" in out
  if [ "$ptype" = "zero" ]; then
    in="$TEST_CSV"; out="${OUT_DIR}/zero_${slug}.jsonl"
  else
    in="$EXAMPLES_JSONL"; out="${OUT_DIR}/few_${slug}.jsonl"
  fi
  local cmd=(python llm_inference/main.py
    --input_file_path "$in"
    --output_file_path "$out"
    --prompt_type "$ptype"
    --model_name "$repo"
    --device "$DEVICE"
    --output_mode "$OUTPUT_MODE")
  if [ "$ptype" = "few" ]; then cmd+=(--num_examples "$NUM_EXAMPLES"); fi
  if [ "$repo" = "$GATED_REPO" ] && [ -n "$HF_TOKEN" ]; then
    cmd+=(--hf_token "$HF_TOKEN")
  fi
  step "$out" "inference ${ptype}-shot ${repo}" "${cmd[@]}"
}

run_eval() {
  local ptype="$1"
  local in="${OUT_DIR}/${ptype}_${slug}.jsonl"
  local oj="${OUT_DIR}/${ptype}_${slug}_processed.jsonl"
  local oc="${OUT_DIR}/${ptype}_${slug}_report.csv"
  step "$oc" "evaluate ${ptype}-shot ${repo}" \
    python post_processing/evaluate.py \
      --input_file "$in" --output_jsonl "$oj" --output_csv "$oc" \
      --prompt_type "$ptype" --model_name "$repo" \
      --output_mode "$OUTPUT_MODE"
}

run_infer zero
run_eval zero
run_infer few
run_eval few

printf '\n\033[1;32m=== DONE ===\033[0m\n'
if [ "${#FAILED[@]}" -gt 0 ]; then
  printf '\033[1;31m  FAILED steps (%d):\033[0m\n' "${#FAILED[@]}"
  for f in "${FAILED[@]}"; do printf '    - %s\n' "$f"; done
  exit 1
fi
printf '  %s done (zero + few).\n' "$repo"
