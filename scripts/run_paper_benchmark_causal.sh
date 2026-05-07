#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON:-python}"
LOG_DIR="outputs/logs/paper_benchmark_causal"
ONLY="qwen3b"
FORCE=0
FAIL_FAST=0
STATUS_FILE=""
OUTPUT_SUBDIR="benchmark_validation_layer_unit"
VALID_CASES="qwen05b,qwen05b_i,qwen15b,qwen15b_i,qwen3b,qwen3b_i,qwen7b,qwen7b_i,qwen14b,qwen14b_i,llama32_1b,llama32_1b_i,llama32_3b,llama32_3b_i,llama31_8b,llama31_8b_i,gemma3_1b,gemma3_1b_i,gemma3_4b,gemma3_4b_i,gemma3_12b,gemma3_12b_i,gemma4_e2b,gemma4_e2b_i,gemma4_e4b,gemma4_e4b_i,gpt_oss_20b"
DOMAINS="language,reasoning,emotion,tom"
METHODS="layer_unit_abs_t,layer_unit_signed_t,layer_unit_dim"
K_VALUES="1,2,5,10,20,50,100,200,500,1000"
N_RANDOM=5
MAX_EVAL_SAMPLES=100
MAX_LENGTH=1024
SCORE_METRIC="mean_margin"
CHOICE_NORMALIZATION="avg_logprob"

usage() {
  cat <<'EOF'
Usage: scripts/run_paper_benchmark_causal.sh [options]

Runs benchmark-style causal validation. For each selected localizer subset, the
script ablates localized units and compares benchmark performance drops against
layer-matched random ablations.

Options:
  --only LIST               Comma-separated case IDs. Default: qwen3b
                            Use --only all for all non-Gemma completed-model cases.
  --domains LIST            Comma-separated domains. Default: language,reasoning,emotion,tom
  --methods LIST            Localizer methods. Default: layer_unit_abs_t,layer_unit_signed_t,layer_unit_dim
  --k-values LIST           K sweep. Default: 1,2,5,10,20,50,100,200,500,1000
  --n-random N              Random ablations per k. Default: 5
  --max-eval-samples N      Labeled benchmark samples per domain. Default: 100
  --max-length N            Forced-choice scoring token limit. Default: 1024
  --score-metric NAME       mean_margin or accuracy. Default: mean_margin
  --choice-normalization N  avg_logprob or sum_logprob. Default: avg_logprob
  --output-subdir DIR       Results subdirectory. Default: benchmark_validation_layer_unit
  --log-dir DIR             Directory for per-job logs. Default: outputs/logs/paper_benchmark_causal
  --status-file PATH        TSV status file. Default: LOG_DIR/status.tsv
  --force                   Re-run even if expected output already exists and is valid.
  --fail-fast               Stop after the first failed job. Default: continue and report failures.
  -h, --help                Show this help message.

Environment:
  PYTHON                    Python executable. Default: python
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
    --max-length)
      MAX_LENGTH="$2"
      shift 2
      ;;
    --score-metric)
      SCORE_METRIC="$2"
      shift 2
      ;;
    --choice-normalization)
      CHOICE_NORMALIZATION="$2"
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

benchmark_complete() {
  local output_dir="$1"
  local json_path="${output_dir}/benchmark_causal.json"
  valid_json "$json_path" \
    && [[ -s "${output_dir}/benchmark_causal_summary.csv" ]] \
    && "$PYTHON_BIN" - "$json_path" "$DOMAINS" "$METHODS" "$K_VALUES" "$N_RANDOM" "$SCORE_METRIC" "$CHOICE_NORMALIZATION" "$MAX_EVAL_SAMPLES" <<'PY'
import json
import sys

(
    path,
    requested_domains,
    requested_methods,
    requested_k_values,
    requested_n_random,
    requested_score_metric,
    requested_choice_normalization,
    requested_max_eval_samples,
) = sys.argv[1:9]

payload = json.load(open(path, encoding="utf-8"))

wanted_domains = {item.strip() for item in requested_domains.split(",") if item.strip()}
have_domains = set((payload.get("domains") or {}).keys())
if have_domains != wanted_domains:
    raise SystemExit(1)

wanted_methods = [item.strip() for item in requested_methods.split(",") if item.strip()]
if list(payload.get("localizer_methods") or []) != wanted_methods:
    raise SystemExit(1)

wanted_k = [int(item.strip()) for item in requested_k_values.split(",") if item.strip()]
if list(payload.get("k_values") or []) != wanted_k:
    raise SystemExit(1)

if int(payload.get("n_random", -1)) != int(requested_n_random):
    raise SystemExit(1)
if payload.get("score_metric") != requested_score_metric:
    raise SystemExit(1)
if payload.get("choice_normalization") != requested_choice_normalization:
    raise SystemExit(1)
if payload.get("max_eval_samples") != int(requested_max_eval_samples):
    raise SystemExit(1)
PY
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

run_benchmark() {
  local case_id="$1"
  local job_id="$2"
  local config="$3"
  local tag="$4"

  selected_case "$case_id" || return 0

  local hidden_dir="outputs/hidden_states/${tag}"
  local results_dir="outputs/results/${tag}"
  local output_dir="${results_dir}/${OUTPUT_SUBDIR}"
  local log_file="${LOG_DIR}/${job_id}.log"
  local started
  started="$(date +%s)"

  echo "================================================================================"
  echo "Job: $job_id"
  echo "Domains: $DOMAINS"
  echo "Methods: $METHODS"
  echo "K values: $K_VALUES"
  echo "Config: $config"
  echo "Hidden states: $hidden_dir"
  echo "Results: $results_dir"
  echo "Output: $output_dir"

  if [[ "$FORCE" -eq 0 && -e "${output_dir}/benchmark_causal.json" ]]; then
    if benchmark_complete "$output_dir"; then
      echo "Skip: existing complete benchmark output. Use --force to re-run."
      record_status "$case_id" "$job_id" "skipped" 0 "$(( $(date +%s) - started ))" "$log_file" "existing complete output"
      return 0
    fi
    echo "Existing benchmark output is incomplete or invalid: $output_dir" >&2
    echo "Use --force after inspecting/removing the partial output." >&2
    record_status "$case_id" "$job_id" "failed" 1 "$(( $(date +%s) - started ))" "$log_file" "existing output incomplete or invalid"
    return 1
  fi

  require_file "$config" || { record_status "$case_id" "$job_id" "failed" 1 "$(( $(date +%s) - started ))" "$log_file" "required config not found"; return 1; }
  require_dir "$hidden_dir" || { record_status "$case_id" "$job_id" "failed" 1 "$(( $(date +%s) - started ))" "$log_file" "required hidden-state directory not found"; return 1; }
  require_dir "$results_dir" || { record_status "$case_id" "$job_id" "failed" 1 "$(( $(date +%s) - started ))" "$log_file" "required results directory not found"; return 1; }

  set +e
  "$PYTHON_BIN" -m brainlike_eval.cli benchmark-causal \
    --config "$config" \
    --hidden-states-dir "$hidden_dir" \
    --results-dir "$results_dir" \
    --output-dir "$output_dir" \
    --domains "$DOMAINS" \
    --localizer-methods "$METHODS" \
    --k-values "$K_VALUES" \
    --n-random "$N_RANDOM" \
    --max-eval-samples "$MAX_EVAL_SAMPLES" \
    --max-length "$MAX_LENGTH" \
    --score-metric "$SCORE_METRIC" \
    --choice-normalization "$CHOICE_NORMALIZATION" \
    2>&1 | tee "$log_file"
  local exit_code="${PIPESTATUS[0]}"
  set -e
  local elapsed="$(( $(date +%s) - started ))"
  if [[ "$exit_code" -eq 0 ]]; then
    record_status "$case_id" "$job_id" "ok" 0 "$elapsed" "$log_file" "completed"
    return 0
  fi
  record_status "$case_id" "$job_id" "failed" "$exit_code" "$elapsed" "$log_file" "benchmark-causal command failed"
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

while IFS='|' read -r case_id job_id config tag; do
  [[ -z "$case_id" || "$case_id" == \#* ]] && continue
  if run_benchmark "$case_id" "$job_id" "$config" "$tag"; then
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
qwen05b|qwen05b_benchmark|configs/models/qwen25_0p5b.yaml|Qwen2.5-0.5B_n500_prontoqa_bigtom
qwen05b_i|qwen05b_i_benchmark|configs/models/qwen25_0p5b_instruct.yaml|Qwen2.5-0.5B-Instruct_n500_prontoqa_bigtom
qwen15b|qwen15b_benchmark|configs/models/qwen25_1p5b.yaml|Qwen2.5-1.5B_n500_prontoqa_bigtom
qwen15b_i|qwen15b_i_benchmark|configs/models/qwen25_1p5b_instruct.yaml|Qwen2.5-1.5B-Instruct_n500_prontoqa_bigtom
qwen3b|qwen3b_benchmark|configs/models/qwen25_3b.yaml|Qwen2.5-3B_n500_prontoqa_bigtom
qwen3b_i|qwen3b_i_benchmark|configs/models/qwen25_3b_instruct.yaml|Qwen2.5-3B-Instruct_n500_prontoqa_bigtom
qwen7b|qwen7b_benchmark|configs/models/qwen25_7b.yaml|Qwen2.5-7B_n500_prontoqa_bigtom
qwen7b_i|qwen7b_i_benchmark|configs/models/qwen25_7b_instruct.yaml|Qwen2.5-7B-Instruct_n500_prontoqa_bigtom
qwen14b|qwen14b_benchmark|configs/models/qwen25_14b.yaml|Qwen2.5-14B_n500_prontoqa_bigtom
qwen14b_i|qwen14b_i_benchmark|configs/models/qwen25_14b_instruct.yaml|Qwen2.5-14B-Instruct_n500_prontoqa_bigtom
llama32_1b|llama32_1b_benchmark|configs/models/llama32_1b.yaml|Llama-3.2-1B_n500_prontoqa_bigtom
llama32_1b_i|llama32_1b_i_benchmark|configs/models/llama32_1b_instruct.yaml|Llama-3.2-1B-Instruct_n500_prontoqa_bigtom
llama32_3b|llama32_3b_benchmark|configs/models/llama32_3b.yaml|Llama-3.2-3B_n500_prontoqa_bigtom
llama32_3b_i|llama32_3b_i_benchmark|configs/models/llama32_3b_instruct.yaml|Llama-3.2-3B-Instruct_n500_prontoqa_bigtom
llama31_8b|llama31_8b_benchmark|configs/models/llama31_8b.yaml|Llama-3.1-8B_n500_prontoqa_bigtom
llama31_8b_i|llama31_8b_i_benchmark|configs/models/llama31_8b_instruct.yaml|Llama-3.1-8B-Instruct_n500_prontoqa_bigtom
gemma3_1b|gemma3_1b_benchmark|configs/models/gemma3_1b.yaml|gemma-3-1b-pt_n500_prontoqa_bigtom
gemma3_1b_i|gemma3_1b_i_benchmark|configs/models/gemma3_1b_it.yaml|gemma-3-1b-it_n500_prontoqa_bigtom
gemma3_4b|gemma3_4b_benchmark|configs/models/gemma3_4b.yaml|gemma-3-4b-pt_n500_prontoqa_bigtom
gemma3_4b_i|gemma3_4b_i_benchmark|configs/models/gemma3_4b_it.yaml|gemma-3-4b-it_n500_prontoqa_bigtom
gemma3_12b|gemma3_12b_benchmark|configs/models/gemma3_12b.yaml|gemma-3-12b-pt_n500_prontoqa_bigtom
gemma3_12b_i|gemma3_12b_i_benchmark|configs/models/gemma3_12b_it.yaml|gemma-3-12b-it_n500_prontoqa_bigtom
gemma4_e2b|gemma4_e2b_benchmark|configs/models/gemma4_e2b.yaml|gemma-4-E2B_n500_prontoqa_bigtom
gemma4_e2b_i|gemma4_e2b_i_benchmark|configs/models/gemma4_e2b_it.yaml|gemma-4-E2B-it_n500_prontoqa_bigtom
gemma4_e4b|gemma4_e4b_benchmark|configs/models/gemma4_e4b.yaml|gemma-4-E4B_n500_prontoqa_bigtom
gemma4_e4b_i|gemma4_e4b_i_benchmark|configs/models/gemma4_e4b_it.yaml|gemma-4-E4B-it_n500_prontoqa_bigtom
gpt_oss_20b|gpt_oss_20b_benchmark|configs/models/gpt_oss_20b.yaml|gpt-oss-20b_n500_prontoqa_bigtom
JOBS

if [[ "${#FAILED_JOBS[@]}" -gt 0 ]]; then
  echo
  echo "Some benchmark-causal jobs failed."
  printf "  %s\n" "${FAILED_JOBS[@]}"
  echo "See status file: $STATUS_FILE"
  exit 1
fi

echo
echo "Done."
