#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"

HF_TOKEN="${HF_TOKEN:-}"
DEVICE="${DEVICE:-cuda}"
NUM_EXAMPLES="${NUM_EXAMPLES:-5}"
SEED="${SEED:-42}"
BERT_MODEL="${BERT_MODEL:-indobenchmark/indobert-large-p2}"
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

SIM_FUNCTIONS=(cosine dot euclidean manhattan)

REPOS=(
  "mistralai/Mistral-7B-Instruct-v0.3"
  "meta-llama/Llama-3.1-8B-Instruct"
  "deepseek-ai/deepseek-llm-7b-chat"
  "Qwen/Qwen2.5-7B-Instruct"
  "GoToCompany/llama3-8b-cpt-sahabatai-v1-instruct"
)
SLUGS=(
  "mistral-7b"
  "llama-3.1-8b"
  "deepseek-7b"
  "qwen2.5-7b"
  "sahabatai-8b"
)

GATED_REPO="meta-llama/Llama-3.1-8B-Instruct"

usage() {
  cat <<'EOF'
Usage:
  ./run_experiment.sh [stage ...]

Stages (can be combined; no args = "all"):
  generate|gen         generate random few-shot examples
  generate-bert|genb   generate BERT few-shot examples (all similarities)
  infer                inference only (zero + few random)
  zero                 zero-shot: inference + evaluation
  few                  few-shot random: inference + evaluation
  bert                 few-shot BERT: inference + evaluation (4 similarities)
  eval                 evaluation only (zero + few random)
  all                  random: generate + zero + few + eval (no BERT)

Env (optional): HF_TOKEN, DEVICE, NUM_EXAMPLES, BERT_MODEL, FORCE, DRY_RUN, STOP_ON_ERROR, OUTPUT_MODE
EOF
}

RUN_GENERATE=0; RUN_GENERATE_BERT=0
RUN_INFER_ZERO=0; RUN_INFER_FEW=0; RUN_BERT=0
RUN_EVAL_ZERO=0;  RUN_EVAL_FEW=0

if [ "$#" -eq 0 ]; then
  set -- all
fi

for arg in "$@"; do
  case "$arg" in
    all) RUN_GENERATE=1; RUN_INFER_ZERO=1; RUN_INFER_FEW=1; RUN_EVAL_ZERO=1; RUN_EVAL_FEW=1 ;;
    generate|gen)          RUN_GENERATE=1 ;;
    generate-bert|genb)    RUN_GENERATE_BERT=1 ;;
    infer)        RUN_INFER_ZERO=1; RUN_INFER_FEW=1 ;;
    zero)         RUN_INFER_ZERO=1; RUN_EVAL_ZERO=1 ;;
    few)          RUN_INFER_FEW=1;  RUN_EVAL_FEW=1 ;;
    bert)         RUN_GENERATE_BERT=1; RUN_BERT=1 ;;
    eval)         RUN_EVAL_ZERO=1;  RUN_EVAL_FEW=1 ;;
    -h|--help|help) usage; exit 0 ;;
    *) echo "Unknown arg: $arg (run '$0 --help')" >&2; exit 2 ;;
  esac
done

FAILED=()
N_SKIP=0
INFER_TIMES=()

log()  { printf '\n\033[1;34m=== %s ===\033[0m\n' "$1"; }
warn() { printf '\033[1;33m[warning]\033[0m %s\n' "$1"; }

fmt_dur() {
  local s=$1 h m
  h=$((s / 3600)); m=$(((s % 3600) / 60)); s=$((s % 60))
  if [ "$h" -gt 0 ]; then printf '%dh%02dm%02ds' "$h" "$m" "$s"
  elif [ "$m" -gt 0 ]; then printf '%dm%02ds' "$m" "$s"
  else printf '%ds' "$s"; fi
}

run() {
  local desc="$1"; shift
  if [ "$DRY_RUN" = "1" ]; then
    printf '  [dry-run] %s\n' "$*"
    return 0
  fi
  log "$desc"
  printf '  $ %s\n' "$*"
  if "$@"; then
    return 0
  fi
  printf '\033[1;31m  !! FAILED: %s\033[0m\n' "$desc" >&2
  FAILED+=("$desc")
  if [ "$STOP_ON_ERROR" = "1" ]; then
    exit 1
  fi
  return 1
}

step() {
  local out="$1" desc="$2"; shift 2
  if [ -f "$out" ] && [ "$FORCE" != "1" ]; then
    printf '  [skip] already exists: %s\n' "$out"
    N_SKIP=$((N_SKIP + 1))
    return 0
  fi
  run "$desc" "$@"
}

bert_examples_file() {
  echo "dataset/test_with_example_bert_${1}.jsonl"
}

printf '\033[1;32mrun_experiment.sh\033[0m — device=%s, num_examples=%s, seed=%s, bert_model=%s, output_mode=%s, out_dir=%s\n' \
  "$DEVICE" "$NUM_EXAMPLES" "$SEED" "$BERT_MODEL" "$OUTPUT_MODE" "$OUT_DIR"
printf 'Models to process:\n'
for i in "${!REPOS[@]}"; do
  printf '  - %s  (slug: %s)\n' "${REPOS[$i]}" "${SLUGS[$i]}"
done

if { [ "$RUN_INFER_ZERO" = "1" ] || [ "$RUN_INFER_FEW" = "1" ]; } && [ -z "$HF_TOKEN" ]; then
  warn "HF_TOKEN is empty. Gated model '$GATED_REPO' will fail to download; set HF_TOKEN=... if needed."
fi

mkdir -p "$OUT_DIR"

if [ "$RUN_GENERATE" = "1" ] || [ "$RUN_INFER_FEW" = "1" ]; then
  step "$EXAMPLES_JSONL" "generate few-shot examples" \
    python get_example/generate_examples.py \
      --train_file "$TRAIN_CSV" \
      --test_file "$TEST_CSV" \
      --num_examples "$NUM_EXAMPLES" \
      --output_file "$EXAMPLES_JSONL" \
      --seed "$SEED"
fi

if [ "$RUN_GENERATE_BERT" = "1" ] || [ "$RUN_BERT" = "1" ]; then
  for sim in "${SIM_FUNCTIONS[@]}"; do
    step "$(bert_examples_file "$sim")" "generate BERT-$sim few-shot examples" \
      python get_example/generate_examples_bert.py \
        --train_file "$TRAIN_CSV" \
        --test_file "$TEST_CSV" \
        --num_examples "$NUM_EXAMPLES" \
        --sim_function "$sim" \
        --bert_model "$BERT_MODEL" \
        --output_file "$(bert_examples_file "$sim")"
  done
fi

run_inference() {
  local idx="$1" repo="$2" ptype="$3" slug="$4"
  local in out desc
  if [ "$ptype" = "zero" ]; then
    in="$TEST_CSV"
    out="${OUT_DIR}/zero_${slug}.jsonl"
  else
    in="$EXAMPLES_JSONL"
    out="${OUT_DIR}/few_${slug}.jsonl"
  fi
  desc="inference ${ptype}-shot (model $((idx+1))/${#REPOS[@]}): ${repo}"

  local cmd=(python llm_inference/main.py
    --input_file_path "$in"
    --output_file_path "$out"
    --prompt_type "$ptype"
    --model_name "$repo"
    --device "$DEVICE"
    --output_mode "$OUTPUT_MODE")
  if [ "$ptype" = "few" ]; then
    cmd+=(--num_examples "$NUM_EXAMPLES")
  fi
  if [ "$repo" = "$GATED_REPO" ] && [ -n "$HF_TOKEN" ]; then
    cmd+=(--hf_token "$HF_TOKEN")
  fi

  local skipped=0 t0 t1 t0e t1e
  if [ -f "$out" ] && [ "$FORCE" != "1" ]; then skipped=1; fi
  t0=$(date '+%F %T'); t0e=$(date +%s)
  step "$out" "$desc" "${cmd[@]}"
  t1=$(date '+%F %T'); t1e=$(date +%s)
  if [ "$skipped" = "1" ]; then
    INFER_TIMES+=("$slug|$ptype|SKIP|-|-|-")
  else
    INFER_TIMES+=("$slug|$ptype|$t0|$t1|$((t1e - t0e))")
  fi
}

for i in "${!REPOS[@]}"; do
  repo="${REPOS[$i]}"; slug="${SLUGS[$i]}"
  [ "$RUN_INFER_ZERO" = "1" ] && run_inference "$i" "$repo" zero "$slug"
  [ "$RUN_INFER_FEW"  = "1" ] && run_inference "$i" "$repo" few  "$slug"
done

run_evaluate() {
  local idx="$1" repo="$2" ptype="$3" slug="$4"
  local in="${OUT_DIR}/${ptype}_${slug}.jsonl"
  local oj="${OUT_DIR}/${ptype}_${slug}_processed.jsonl"
  local oc="${OUT_DIR}/${ptype}_${slug}_report.csv"
  local desc="evaluate ${ptype}-shot (model $((idx+1))/${#REPOS[@]}): ${repo}"

  step "$oc" "$desc" \
    python post_processing/evaluate.py \
      --input_file "$in" \
      --output_jsonl "$oj" \
      --output_csv "$oc" \
      --prompt_type "$ptype" \
      --model_name "$repo" \
      --output_mode "$OUTPUT_MODE"
}

for i in "${!REPOS[@]}"; do
  repo="${REPOS[$i]}"; slug="${SLUGS[$i]}"
  [ "$RUN_EVAL_ZERO" = "1" ] && run_evaluate "$i" "$repo" zero "$slug"
  [ "$RUN_EVAL_FEW"  = "1" ] && run_evaluate "$i" "$repo" few  "$slug"
done

run_bert_inference() {
  local idx="$1" repo="$2" sim="$3" slug="$4"
  local in out desc
  in="$(bert_examples_file "$sim")"
  out="${OUT_DIR}/few_bert_${sim}_${slug}.jsonl"
  desc="inference few-shot BERT-${sim} (model $((idx+1))/${#REPOS[@]}): ${repo}"

  local cmd=(python llm_inference/main.py
    --input_file_path "$in"
    --output_file_path "$out"
    --prompt_type few
    --num_examples "$NUM_EXAMPLES"
    --model_name "$repo"
    --device "$DEVICE"
    --output_mode "$OUTPUT_MODE")
  if [ "$repo" = "$GATED_REPO" ] && [ -n "$HF_TOKEN" ]; then
    cmd+=(--hf_token "$HF_TOKEN")
  fi

  step "$out" "$desc" "${cmd[@]}"
}

run_bert_evaluate() {
  local idx="$1" repo="$2" sim="$3" slug="$4"
  local in="${OUT_DIR}/few_bert_${sim}_${slug}.jsonl"
  local oj="${OUT_DIR}/few_bert_${sim}_${slug}_processed.jsonl"
  local oc="${OUT_DIR}/few_bert_${sim}_${slug}_report.csv"
  local desc="evaluate few-shot BERT-${sim} (model $((idx+1))/${#REPOS[@]}): ${repo}"

  step "$oc" "$desc" \
    python post_processing/evaluate.py \
      --input_file "$in" \
      --output_jsonl "$oj" \
      --output_csv "$oc" \
      --prompt_type few \
      --model_name "$repo" \
      --output_mode "$OUTPUT_MODE"
}

if [ "$RUN_BERT" = "1" ]; then
  for sim in "${SIM_FUNCTIONS[@]}"; do
    for i in "${!REPOS[@]}"; do
      repo="${REPOS[$i]}"; slug="${SLUGS[$i]}"
      run_bert_inference "$i" "$repo" "$sim" "$slug"
    done
  done
  for sim in "${SIM_FUNCTIONS[@]}"; do
    for i in "${!REPOS[@]}"; do
      repo="${REPOS[$i]}"; slug="${SLUGS[$i]}"
      run_bert_evaluate "$i" "$repo" "$sim" "$slug"
    done
  done
fi

if [ "${#INFER_TIMES[@]}" -gt 0 ]; then
  printf '\n\033[1;36m=== INFERENCE TIME PER MODEL ===\033[0m\n'
  printf '%-16s %-6s %-20s %-20s %-10s\n' "model" "mode" "start" "end" "duration"
  printf '%-16s %-6s %-20s %-20s %-10s\n' "-----" "----" "-----" "---" "--------"
  for row in "${INFER_TIMES[@]}"; do
    IFS='|' read -r slug ptype t0 t1 dur <<< "$row"
    if [ "$t0" = "SKIP" ]; then
      printf '%-16s %-6s %s\n' "$slug" "$ptype" "SKIP (file already exists)"
    else
      printf '%-16s %-6s %-20s %-20s %-10s\n' \
        "$slug" "$ptype" "$t0" "$t1" "$(fmt_dur "$dur")"
    fi
  done
fi

printf '\n\033[1;32m=== DONE ===\033[0m\n'
printf '  Steps skipped (output already exists): %d\n' "$N_SKIP"
if [ "${#FAILED[@]}" -gt 0 ]; then
  printf '\033[1;31m  FAILED steps (%d):\033[0m\n' "${#FAILED[@]}"
  for f in "${FAILED[@]}"; do printf '    - %s\n' "$f"; done
  exit 1
fi
printf '  All steps completed.\n'
exit 0
