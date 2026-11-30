#!/usr/bin/env bash
# =============================================================================
# run_one_model.sh
# =================
# Jalankan Eksperimen 1 (Rafi / random: zero-shot + few-shot) untuk SATU model.
#
# Gunanya memecah Eksperimen 1 menjadi beberapa job paralel (satu job per model,
# satu GPU) supaya beberapa GPU kosong bisa dipakai sekaligus. Untuk memproses
# SEMUA 5 model secara sekuensial di 1 GPU, pakai run_experiment.sh all.
#
# Pemakaian (dari folder experiment/):
#   ./run_one_model.sh "mistralai/Mistral-7B-Instruct-v0.3:mistral-7b"
#   MODEL="Qwen/Qwen2.5-7B-Instruct:qwen2.5-7b" ./run_one_model.sh
#
# Variabel lingkungan: HF_TOKEN, DEVICE, NUM_EXAMPLES, SEED, FORCE, DRY_RUN,
#                      STOP_ON_ERROR, MODEL (alternatif argumen posisi),
#                      OUTPUT_MODE=structured (Eksperimen 3, hasil di output_pydantic/).
# =============================================================================

set -uo pipefail
cd "$(dirname "$0")"

HF_TOKEN="${HF_TOKEN:-}"
DEVICE="${DEVICE:-cuda}"
NUM_EXAMPLES="${NUM_EXAMPLES:-5}"
SEED="${SEED:-42}"
FORCE="${FORCE:-0}"
# OUTPUT_MODE=free        -> Eksperimen 1 & 2 (teks bebas), hasil di output/
# OUTPUT_MODE=structured  -> Eksperimen 3 (JSON Pydantic + constrained decoding),
#                            hasil di output_pydantic/ (folder terpisah, supaya
#                            hasil lama tidak tertimpa / tidak ter-skip).
OUTPUT_MODE="${OUTPUT_MODE:-free}"
case "$OUTPUT_MODE" in
  free)       DEFAULT_OUT_DIR="output" ;;
  structured) DEFAULT_OUT_DIR="output_pydantic" ;;
  *) echo "OUTPUT_MODE harus 'free' atau 'structured' (sekarang: $OUTPUT_MODE)" >&2; exit 2 ;;
esac
OUT_DIR="${OUT_DIR:-$DEFAULT_OUT_DIR}"
DRY_RUN="${DRY_RUN:-0}"
STOP_ON_ERROR="${STOP_ON_ERROR:-0}"

TEST_CSV="dataset/test.csv"
TRAIN_CSV="dataset/train.csv"
EXAMPLES_JSONL="dataset/test_with_example.jsonl"

# Model yang gated (wajib --hf_token saat inferensi).
GATED_REPO="meta-llama/Llama-3.1-8B-Instruct"

# Ambil "repo:slug" dari argumen pertama, atau env MODEL.
ENTRY="${1:-${MODEL:-}}"
if [ -z "$ENTRY" ]; then
  echo "Gunakan: $0 \"<repo>:<slug>\"" >&2
  echo "Contoh : $0 \"Qwen/Qwen2.5-7B-Instruct:qwen2.5-7b\"" >&2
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
  printf '\033[1;31m  !! GAGAL: %s\033[0m\n' "$desc" >&2
  FAILED+=("$desc")
  if [ "$STOP_ON_ERROR" = "1" ]; then exit 1; fi
  return 1
}

step() {
  local out="$1" desc="$2"; shift 2
  if [ -f "$out" ] && [ "$FORCE" != "1" ]; then
    printf '  [skip] sudah ada: %s\n' "$out"
    return 0
  fi
  run "$desc" "$@"
}

mkdir -p "$OUT_DIR"

printf '\033[1;32mrun_one_model.sh\033[0m — model=%s (slug=%s), device=%s, num_examples=%s, output_mode=%s, out_dir=%s\n' \
  "$repo" "$slug" "$DEVICE" "$NUM_EXAMPLES" "$OUTPUT_MODE" "$OUT_DIR"

# ---------------------------------------------------------------------------
# Tahap 0 — generate contoh few-shot random (sekali, dibagi semua model).
# Seed tetap sehingga bila beberapa job start bersamaan, output-nya identik.
# ---------------------------------------------------------------------------
step "$EXAMPLES_JSONL" "generate contoh few-shot (random)" \
  python get_example/generate_examples.py \
    --train_file "$TRAIN_CSV" --test_file "$TEST_CSV" \
    --num_examples "$NUM_EXAMPLES" --output_file "$EXAMPLES_JSONL" --seed "$SEED"

# ---------------------------------------------------------------------------
# Tahap 1 + 2 — inferensi & evaluasi zero-shot, lalu few-shot.
# ---------------------------------------------------------------------------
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
  step "$out" "inferensi ${ptype}-shot ${repo}" "${cmd[@]}"
}

run_eval() {
  local ptype="$1"
  local in="${OUT_DIR}/${ptype}_${slug}.jsonl"
  local oj="${OUT_DIR}/${ptype}_${slug}_processed.jsonl"
  local oc="${OUT_DIR}/${ptype}_${slug}_report.csv"
  step "$oc" "evaluasi ${ptype}-shot ${repo}" \
    python post_processing/evaluate.py \
      --input_file "$in" --output_jsonl "$oj" --output_csv "$oc" \
      --prompt_type "$ptype" --model_name "$repo" \
      --output_mode "$OUTPUT_MODE"
}

run_infer zero
run_eval zero
run_infer few
run_eval few

# ---------------------------------------------------------------------------
# Ringkasan
# ---------------------------------------------------------------------------
printf '\n\033[1;32m=== SELESAI ===\033[0m\n'
if [ "${#FAILED[@]}" -gt 0 ]; then
  printf '\033[1;31m  Langkah GAGAL (%d):\033[0m\n' "${#FAILED[@]}"
  for f in "${FAILED[@]}"; do printf '    - %s\n' "$f"; done
  exit 1
fi
printf '  %s selesai (zero + few).\n' "$repo"
