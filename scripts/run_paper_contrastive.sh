#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON:-python}"
LOG_DIR="outputs/logs/paper_contrastive"
ONLY="qwen3b"
FORCE=0
FAIL_FAST=0
STATUS_FILE=""
OUTPUT_SUBDIR="contrastive_validation_layer_unit"
VALID_CASES="qwen3b,qwen7b_i,llama8b_i"
DOMAINS="language"
METHODS="layer_unit_abs_t,layer_unit_signed_t,layer_unit_dim"
K_VALUES="1,2,5,10,20,50,100,200,500,1000"
N_RANDOM=5
MAX_EVAL_SAMPLES=100

usage() {
  cat <<'EOF'
Usage: scripts/run_paper_contrastive.sh [options]

Runs held-out target-vs-control causal validation for localizer contrasts.
This is designed for questions like language: does ablating the localized subset
damage held-out target stimuli more than held-out control stimuli?

Options:
  --only LIST          Comma-separated case IDs. Default: qwen3b
                       Available: qwen3b,qwen7b_i,llama8b_i
  --domains LIST       Comma-separated domains. Default: language
  --methods LIST       Localizer methods. Default: layer_unit_abs_t,layer_unit_signed_t,layer_unit_dim
  --k-values LIST      K sweep. Default: 1,2,5,10,20,50,100,200,500,1000
  --n-random N         Random ablations per k. Default: 5
  --max-eval-samples N Held-out target/control samples per side. Default: 100
  --output-subdir DIR  Results subdirectory. Default: contrastive_validation_layer_unit
  --log-dir DIR        Directory for per-job logs. Default: outputs/logs/paper_contrastive
  --status-file PATH   TSV status file. Default: LOG_DIR/status.tsv
  --force              Re-run even if expected output already exists and is valid.
  --fail-fast          Stop after the first failed job. Default: continue and report failures.
  -h, --help           Show this help message.

Approximate serial time on RTX 5090, layer-unit methods, language only:
  qwen3b:      10-30 min
  qwen7b_i:    30-90 min
  llama8b_i:   30-90 min
All four domains are roughly 3-4x the language-only estimate.

Environment:
  PYTHON               Python executable. Default: python
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --only)
      ONLY="$2"
      shift 2
      ;;
    --domains)
      DOMAINS="$2"
      shift 2
      ;;
    --methods)
      METHODS="$2"
      shift 2
      ;;
    --k-values)
      K_VALUES="$2"
      shift 2
      ;;
    --n-random)
      N_RANDOM="$2"
      shift 2
      ;;
    --max-eval-samples)
      MAX_EVAL_SAMPLES="$2"
      shift 2
      ;;
    --output-subdir)
      OUTPUT_SUBDIR="$2"
      shift 2
      ;;
    --log-dir)
      LOG_DIR="$2"
      shift 2
      ;;
    --status-file)
      STATUS_FILE="$2"
      shift 2
      ;;
    --force)
      FORCE=1
      shift
      ;;
    --fail-fast)
      FAIL_FAST=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

export PYTHONDONTWRITEBYTECODE="${PYTHONDONTWRITEBYTECODE:-1}"
export PYTHONPATH="${PYTHONPATH:-src}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"

mkdir -p "$LOG_DIR" "$MPLCONFIGDIR"
if [[ -z "$STATUS_FILE" ]]; then
  STATUS_FILE="${LOG_DIR}/status.tsv"
fi
if [[ ! -s "$STATUS_FILE" ]]; then
  printf "timestamp\tcase\tjob\tstatus\texit_code\tseconds\tlog\tmessage\n" > "$STATUS_FILE"
fi

FAILED_JOBS=()

valid_json() {
  local path="$1"
  [[ -s "$path" ]] && "$PYTHON_BIN" -m json.tool "$path" >/dev/null
}

contrastive_complete() {
  local output_dir="$1"
  valid_json "${output_dir}/contrastive_causal.json" \
    && [[ -s "${output_dir}/contrastive_causal_summary.csv" ]]
}

validate_only() {
  [[ "$ONLY" == "all" ]] && return 0
  IFS=',' read -ra requested_cases <<< "$ONLY"
  for case_id in "${requested_cases[@]}"; do
    if [[ ",$VALID_CASES," != *",$case_id,"* ]]; then
      echo "Unknown --only case: $case_id" >&2
      echo "Valid cases: $VALID_CASES" >&2
      exit 2
    fi
  done
}

selected_case() {
  local case_id="$1"
  [[ "$ONLY" == "all" ]] && return 0
  [[ ",$ONLY," == *",$case_id,"* ]]
}

record_status() {
  local case_id="$1"
  local job_id="$2"
  local status="$3"
  local exit_code="$4"
  local seconds="$5"
  local log_file="$6"
  local message="$7"
  message="${message//$'\t'/ }"
  message="${message//$'\n'/ }"
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
    "$(date -Iseconds)" "$case_id" "$job_id" "$status" "$exit_code" "$seconds" "$log_file" "$message" \
    >> "$STATUS_FILE"
}

require_file() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo "Required file not found: $path" >&2
    return 1
  fi
}

require_dir() {
  local path="$1"
  if [[ ! -d "$path" ]]; then
    echo "Required directory not found: $path" >&2
    return 1
  fi
}

run_contrastive() {
  local case_id="$1"
  local job_id="$2"
  local config="$3"
  local tag="$4"
  local estimate="$5"

  selected_case "$case_id" || return 0

  local hidden_dir="outputs/hidden_states/${tag}"
  local results_dir="outputs/results/${tag}"
  local output_dir="${results_dir}/${OUTPUT_SUBDIR}"
  local log_file="${LOG_DIR}/${job_id}.log"
  local started
  started="$(date +%s)"

  echo "================================================================================"
  echo "Job: $job_id"
  echo "Estimate: $estimate"
  echo "Domains: $DOMAINS"
  echo "Methods: $METHODS"
  echo "K values: $K_VALUES"
  echo "Config: $config"
  echo "Hidden states: $hidden_dir"
  echo "Results: $results_dir"
  echo "Output: $output_dir"

  if [[ "$FORCE" -eq 0 && -e "${output_dir}/contrastive_causal.json" ]]; then
    if contrastive_complete "$output_dir"; then
      echo "Skip: existing complete contrastive output. Use --force to re-run."
      record_status "$case_id" "$job_id" "skipped" 0 "$(( $(date +%s) - started ))" "$log_file" "existing complete output"
      return 0
    fi
    echo "Existing contrastive output is incomplete or invalid: $output_dir" >&2
    echo "Use --force after inspecting/removing the partial output." >&2
    record_status "$case_id" "$job_id" "failed" 1 "$(( $(date +%s) - started ))" "$log_file" "existing output incomplete or invalid"
    return 1
  fi

  require_file "$config" || { record_status "$case_id" "$job_id" "failed" 1 "$(( $(date +%s) - started ))" "$log_file" "required config not found"; return 1; }
  require_dir "$hidden_dir" || { record_status "$case_id" "$job_id" "failed" 1 "$(( $(date +%s) - started ))" "$log_file" "required hidden-state directory not found"; return 1; }
  require_dir "$results_dir" || { record_status "$case_id" "$job_id" "failed" 1 "$(( $(date +%s) - started ))" "$log_file" "required results directory not found"; return 1; }

  set +e
  "$PYTHON_BIN" -m brainlike_eval.cli contrastive-causal \
    --config "$config" \
    --hidden-states-dir "$hidden_dir" \
    --results-dir "$results_dir" \
    --output-dir "$output_dir" \
    --domains "$DOMAINS" \
    --localizer-methods "$METHODS" \
    --k-values "$K_VALUES" \
    --n-random "$N_RANDOM" \
    --max-eval-samples "$MAX_EVAL_SAMPLES" \
    2>&1 | tee "$log_file"
  local exit_code="${PIPESTATUS[0]}"
  set -e
  local elapsed="$(( $(date +%s) - started ))"
  if [[ "$exit_code" -eq 0 ]]; then
    record_status "$case_id" "$job_id" "ok" 0 "$elapsed" "$log_file" "completed"
    return 0
  fi
  record_status "$case_id" "$job_id" "failed" "$exit_code" "$elapsed" "$log_file" "contrastive-causal command failed"
  return "$exit_code"
}

echo "Root: $ROOT"
echo "Python: $PYTHON_BIN"
echo "Cases: $ONLY"
echo "Logs: $LOG_DIR"
echo "Status: $STATUS_FILE"
echo "Output subdir: $OUTPUT_SUBDIR"
echo "Failure policy: $([[ "$FAIL_FAST" -eq 1 ]] && echo fail-fast || echo continue-on-error)"
echo

validate_only

while IFS='|' read -r case_id job_id config tag estimate; do
  [[ -z "$case_id" || "$case_id" == \#* ]] && continue
  if run_contrastive "$case_id" "$job_id" "$config" "$tag" "$estimate"; then
    :
  else
    exit_code="$?"
    FAILED_JOBS+=("${job_id}:${exit_code}")
    echo "FAILED: $job_id (exit $exit_code). Continuing to next job." >&2
    if [[ "$FAIL_FAST" -eq 1 ]]; then
      echo "Stopping because --fail-fast was requested." >&2
      exit "$exit_code"
    fi
  fi
done <<'JOBS'
qwen3b|qwen3b_contrastive|configs/models/qwen25_3b.yaml|Qwen2.5-3B_n500_prontoqa_bigtom|10-30 min for language only; 40-120 min for all four domains
qwen7b_i|qwen7b_i_contrastive|configs/models/qwen25_7b_instruct.yaml|Qwen2.5-7B-Instruct_n500_prontoqa_bigtom|30-90 min for language only; 2-5 hours for all four domains
llama8b_i|llama8b_i_contrastive|configs/models/llama31_8b_instruct.yaml|Llama-3.1-8B-Instruct_n500_prontoqa_bigtom|30-90 min for language only; 2-5 hours for all four domains
JOBS

if [[ "${#FAILED_JOBS[@]}" -gt 0 ]]; then
  echo
  echo "Some contrastive jobs failed."
  printf "  %s\n" "${FAILED_JOBS[@]}"
  echo "See status file: $STATUS_FILE"
  exit 1
fi

echo
echo "Done."
