#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON:-python}"
LOG_DIR="outputs/logs/paper_controls"
ONLY="all"
FORCE=0
RUN_SUMMARY=1
RUN_FIGURES=1
VALID_CASES="qwen3b,qwen14b_i,llama8b_i"
FAIL_FAST=0
INCLUDE_DOMAIN_SWAP=0
STATUS_FILE=""

usage() {
  cat <<'EOF'
Usage: scripts/run_paper_controls.sh [options]

Runs paper control jobs:
  - null localizer controls
  - held-out k validation
  - control-run summary
  - paper figure regeneration

Options:
  --only LIST          Comma-separated case IDs. Default: all
                       Available: qwen3b,qwen14b_i,llama8b_i
  --log-dir DIR       Directory for per-job logs. Default: outputs/logs/paper_controls
  --status-file PATH  TSV status file. Default: LOG_DIR/status.tsv
  --force             Re-run even if the expected output already exists and is non-empty.
  --fail-fast         Stop after the first failed job. Default: continue and report failures.
  --include-domain-swap
                      Also run the expensive domain-swap null localizer. Default: off.
  --no-summary        Do not run scripts/summarize_control_runs.py at the end.
  --no-figures        Do not run scripts/make_paper_figures.py at the end.
  -h, --help          Show this help message.

Environment:
  PYTHON              Python executable. Default: python

Approximate serial time:
  qwen3b controls:       2-4 hours
  qwen14b_i controls:    7-14 hours
  llama8b_i controls:    3.5-8 hours
  all controls:          12.5-26 hours
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --only)
      ONLY="$2"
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
    --include-domain-swap)
      INCLUDE_DOMAIN_SWAP=1
      shift
      ;;
    --no-summary)
      RUN_SUMMARY=0
      shift
      ;;
    --no-figures)
      RUN_FIGURES=0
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

mkdir -p "$LOG_DIR" "$MPLCONFIGDIR" paper/figures/control_runs
if [[ -z "$STATUS_FILE" ]]; then
  STATUS_FILE="${LOG_DIR}/status.tsv"
fi
if [[ ! -s "$STATUS_FILE" ]]; then
  printf "timestamp\tkind\tcase\tjob\tstatus\texit_code\tseconds\tlog\tmessage\n" > "$STATUS_FILE"
fi

FAILED_JOBS=()

valid_json() {
  local path="$1"
  [[ -s "$path" ]] && "$PYTHON_BIN" -m json.tool "$path" >/dev/null
}

control_complete() {
  local control_dir="$1"
  valid_json "${control_dir}/summary.json" \
    && [[ -s "${control_dir}/causal_validation/exp1_sweep.json" ]] \
    && [[ -s "${control_dir}/causal_validation_dim/exp1_sweep.json" ]]
}

domain_swap_job() {
  [[ "$1" == *"_domain_swap" ]]
}

heldout_complete() {
  local control_dir="$1"
  valid_json "${control_dir}/heldout_k_summary.json" \
    && [[ -s "${control_dir}/heldout_k_summary.csv" ]] \
    && [[ -s "${control_dir}/t_test/selection/exp1_sweep.json" ]] \
    && [[ -s "${control_dir}/t_test/heldout/exp1_sweep.json" ]] \
    && [[ -s "${control_dir}/dim/selection/exp1_sweep.json" ]] \
    && [[ -s "${control_dir}/dim/heldout/exp1_sweep.json" ]]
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
  local kind="$1"
  local case_id="$2"
  local job_id="$3"
  local status="$4"
  local exit_code="$5"
  local seconds="$6"
  local log_file="$7"
  local message="$8"
  message="${message//$'\t'/ }"
  message="${message//$'\n'/ }"
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
    "$(date -Iseconds)" "$kind" "$case_id" "$job_id" "$status" "$exit_code" "$seconds" "$log_file" "$message" \
    >> "$STATUS_FILE"
}

run_null_localizer() {
  local case_id="$1"
  local job_id="$2"
  local config="$3"
  local tag="$4"
  local suffix="$5"
  local control_type="$6"
  local estimate="$7"

  selected_case "$case_id" || return 0

  local hidden_dir="outputs/hidden_states/${tag}"
  local results_dir="outputs/results/${tag}"
  local control_dir="outputs/results/${tag}${suffix}"
  local expected="${control_dir}/summary.json"
  local log_file="${LOG_DIR}/${job_id}.log"
  local started
  started="$(date +%s)"

  echo "================================================================================"
  echo "Job: $job_id"
  echo "Estimate: $estimate"
  echo "Control type: $control_type"
  echo "Config: $config"
  echo "Hidden states: $hidden_dir"
  echo "Results: $results_dir"
  echo "Control output: $control_dir"

  if [[ "$FORCE" -eq 0 && -e "$expected" ]]; then
    if control_complete "$control_dir"; then
      echo "Skip: existing complete control output. Use --force to re-run."
      record_status "null" "$case_id" "$job_id" "skipped" 0 "$(( $(date +%s) - started ))" "$log_file" "existing complete output"
      return 0
    fi
    echo "Existing control output is incomplete or invalid: $control_dir" >&2
    echo "Use --force after inspecting/removing the partial output." >&2
    record_status "null" "$case_id" "$job_id" "failed" 1 "$(( $(date +%s) - started ))" "$log_file" "existing output incomplete or invalid"
    return 1
  fi

  if [[ "$FORCE" -eq 0 && -d "$control_dir" ]]; then
    echo "Existing control directory has no complete summary: $control_dir" >&2
    echo "Use --force after inspecting/removing the partial output." >&2
    record_status "null" "$case_id" "$job_id" "failed" 1 "$(( $(date +%s) - started ))" "$log_file" "existing directory has no complete summary"
    return 1
  fi

  require_file "$config" || { record_status "null" "$case_id" "$job_id" "failed" 1 "$(( $(date +%s) - started ))" "$log_file" "required config not found"; return 1; }
  require_dir "$hidden_dir" || { record_status "null" "$case_id" "$job_id" "failed" 1 "$(( $(date +%s) - started ))" "$log_file" "required hidden-state directory not found"; return 1; }
  require_dir "$results_dir" || { record_status "null" "$case_id" "$job_id" "failed" 1 "$(( $(date +%s) - started ))" "$log_file" "required results directory not found"; return 1; }

  set +e
  "$PYTHON_BIN" -m brainlike_eval.cli null-localizer \
    --config "$config" \
    --hidden-states-dir "$hidden_dir" \
    --results-dir "$results_dir" \
    --control-dir "$control_dir" \
    --control-type "$control_type" \
    --localizer-methods t_test,dim \
    --experiments ablation \
    2>&1 | tee "$log_file"
  local exit_code="${PIPESTATUS[0]}"
  set -e
  local elapsed="$(( $(date +%s) - started ))"
  if [[ "$exit_code" -eq 0 ]]; then
    record_status "null" "$case_id" "$job_id" "ok" 0 "$elapsed" "$log_file" "completed"
    return 0
  fi
  record_status "null" "$case_id" "$job_id" "failed" "$exit_code" "$elapsed" "$log_file" "null-localizer command failed"
  return "$exit_code"
}

run_heldout_k() {
  local case_id="$1"
  local job_id="$2"
  local config="$3"
  local tag="$4"
  local suffix="$5"
  local estimate="$6"

  selected_case "$case_id" || return 0

  local hidden_dir="outputs/hidden_states/${tag}"
  local results_dir="outputs/results/${tag}"
  local control_dir="outputs/results/${tag}${suffix}"
  local expected="${control_dir}/heldout_k_summary.csv"
  local log_file="${LOG_DIR}/${job_id}.log"
  local started
  started="$(date +%s)"

  echo "================================================================================"
  echo "Job: $job_id"
  echo "Estimate: $estimate"
  echo "Config: $config"
  echo "Hidden states: $hidden_dir"
  echo "Results: $results_dir"
  echo "Heldout output: $control_dir"

  if [[ "$FORCE" -eq 0 && -e "$expected" ]]; then
    if heldout_complete "$control_dir"; then
      echo "Skip: existing complete heldout-k output. Use --force to re-run."
      record_status "heldout" "$case_id" "$job_id" "skipped" 0 "$(( $(date +%s) - started ))" "$log_file" "existing complete output"
      return 0
    fi
    echo "Existing heldout-k output is incomplete or invalid: $control_dir" >&2
    echo "Use --force after inspecting/removing the partial output." >&2
    record_status "heldout" "$case_id" "$job_id" "failed" 1 "$(( $(date +%s) - started ))" "$log_file" "existing output incomplete or invalid"
    return 1
  fi

  if [[ "$FORCE" -eq 0 && -d "$control_dir" ]]; then
    echo "Existing heldout-k directory has no complete summary: $control_dir" >&2
    echo "Use --force after inspecting/removing the partial output." >&2
    record_status "heldout" "$case_id" "$job_id" "failed" 1 "$(( $(date +%s) - started ))" "$log_file" "existing directory has no complete summary"
    return 1
  fi

  require_file "$config" || { record_status "heldout" "$case_id" "$job_id" "failed" 1 "$(( $(date +%s) - started ))" "$log_file" "required config not found"; return 1; }
  require_dir "$hidden_dir" || { record_status "heldout" "$case_id" "$job_id" "failed" 1 "$(( $(date +%s) - started ))" "$log_file" "required hidden-state directory not found"; return 1; }
  require_dir "$results_dir" || { record_status "heldout" "$case_id" "$job_id" "failed" 1 "$(( $(date +%s) - started ))" "$log_file" "required results directory not found"; return 1; }

  set +e
  "$PYTHON_BIN" -m brainlike_eval.cli heldout-k \
    --config "$config" \
    --hidden-states-dir "$hidden_dir" \
    --results-dir "$results_dir" \
    --control-dir "$control_dir" \
    --localizer-methods t_test,dim \
    --heldout-fraction 0.5 \
    2>&1 | tee "$log_file"
  local exit_code="${PIPESTATUS[0]}"
  set -e
  local elapsed="$(( $(date +%s) - started ))"
  if [[ "$exit_code" -eq 0 ]]; then
    record_status "heldout" "$case_id" "$job_id" "ok" 0 "$elapsed" "$log_file" "completed"
    return 0
  fi
  record_status "heldout" "$case_id" "$job_id" "failed" "$exit_code" "$elapsed" "$log_file" "heldout-k command failed"
  return "$exit_code"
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

echo "Root: $ROOT"
echo "Python: $PYTHON_BIN"
echo "Cases: $ONLY"
echo "Logs: $LOG_DIR"
echo "Status: $STATUS_FILE"
echo "Failure policy: $([[ "$FAIL_FAST" -eq 1 ]] && echo fail-fast || echo continue-on-error)"
echo

validate_only

while IFS='|' read -r kind case_id job_id config tag suffix control_type estimate; do
  [[ -z "$kind" || "$kind" == \#* ]] && continue
  if domain_swap_job "$job_id" && [[ "$INCLUDE_DOMAIN_SWAP" -eq 0 ]]; then
    record_status "$kind" "$case_id" "$job_id" "skipped" 0 0 "${LOG_DIR}/${job_id}.log" "domain-swap skipped; pass --include-domain-swap to run"
    continue
  fi
  if [[ "$kind" == "null" ]]; then
    if run_null_localizer "$case_id" "$job_id" "$config" "$tag" "$suffix" "$control_type" "$estimate"; then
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
  elif [[ "$kind" == "heldout" ]]; then
    if run_heldout_k "$case_id" "$job_id" "$config" "$tag" "$suffix" "$estimate"; then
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
  else
    echo "Unknown job kind: $kind" >&2
    exit 2
  fi
done <<'JOBS'
null|qwen3b|qwen3b_shuffled|configs/models/qwen25_3b.yaml|Qwen2.5-3B_n500_prontoqa_bigtom|__shuffled_labels|shuffled-labels|35-75 min
null|qwen3b|qwen3b_domain_swap|configs/models/qwen25_3b.yaml|Qwen2.5-3B_n500_prontoqa_bigtom|__domain_swap|domain-swap|opt-in; 2-6 hours
heldout|qwen3b|qwen3b_heldout_k|configs/models/qwen25_3b.yaml|Qwen2.5-3B_n500_prontoqa_bigtom|__heldout_k||45-100 min
null|qwen14b_i|qwen14b_i_shuffled|configs/models/qwen25_14b_instruct.yaml|Qwen2.5-14B-Instruct_n500_prontoqa_bigtom|__shuffled_labels|shuffled-labels|3-6 hours
heldout|qwen14b_i|qwen14b_i_heldout_k|configs/models/qwen25_14b_instruct.yaml|Qwen2.5-14B-Instruct_n500_prontoqa_bigtom|__heldout_k||4-8 hours
null|llama8b_i|llama8b_i_shuffled|configs/models/llama31_8b_instruct.yaml|Llama-3.1-8B-Instruct_n500_prontoqa_bigtom|__shuffled_labels|shuffled-labels|1.5-3.5 hours
heldout|llama8b_i|llama8b_i_heldout_k|configs/models/llama31_8b_instruct.yaml|Llama-3.1-8B-Instruct_n500_prontoqa_bigtom|__heldout_k||2-4.5 hours
JOBS

if [[ "${#FAILED_JOBS[@]}" -gt 0 ]]; then
  echo
  echo "Some control jobs failed. Skipping summary/figure regeneration because selected outputs are incomplete."
  printf "  %s\n" "${FAILED_JOBS[@]}"
  echo "See status file: $STATUS_FILE"
  exit 1
fi

SUMMARY_ARGS=()
add_case_summary_runs() {
  local case_id="$1"
  shift
  selected_case "$case_id" || return 0
  while [[ $# -gt 0 ]]; do
    local label="$1"
    local path="$2"
    require_dir "$path"
    SUMMARY_ARGS+=(--run "${label}:${path}")
    shift 2
  done
}

if [[ "$RUN_SUMMARY" -eq 1 ]]; then
  add_case_summary_runs qwen3b \
    real_qwen3b outputs/results/Qwen2.5-3B_n500_prontoqa_bigtom \
    qwen3b_shuffled outputs/results/Qwen2.5-3B_n500_prontoqa_bigtom__shuffled_labels
  if [[ "$INCLUDE_DOMAIN_SWAP" -eq 1 ]]; then
    add_case_summary_runs qwen3b \
      qwen3b_domain_swap outputs/results/Qwen2.5-3B_n500_prontoqa_bigtom__domain_swap
  fi

  add_case_summary_runs qwen14b_i \
    real_qwen14b_i outputs/results/Qwen2.5-14B-Instruct_n500_prontoqa_bigtom \
    qwen14b_i_shuffled outputs/results/Qwen2.5-14B-Instruct_n500_prontoqa_bigtom__shuffled_labels

  add_case_summary_runs llama8b_i \
    real_llama8b_i outputs/results/Llama-3.1-8B-Instruct_n500_prontoqa_bigtom \
    llama8b_i_shuffled outputs/results/Llama-3.1-8B-Instruct_n500_prontoqa_bigtom__shuffled_labels

  if [[ "${#SUMMARY_ARGS[@]}" -eq 0 ]]; then
    echo "No selected summary runs. This should be unreachable after --only validation." >&2
    exit 1
  fi

  echo "================================================================================"
  echo "Summarizing control runs"
  "$PYTHON_BIN" scripts/summarize_control_runs.py \
    "${SUMMARY_ARGS[@]}" \
    --out-dir paper/figures/control_runs \
    2>&1 | tee "${LOG_DIR}/summarize_control_runs.log"
fi

if [[ "$RUN_FIGURES" -eq 1 ]]; then
  echo "================================================================================"
  echo "Regenerating paper figures"
  "$PYTHON_BIN" scripts/make_paper_figures.py \
    2>&1 | tee "${LOG_DIR}/make_paper_figures.log"
fi

echo
echo "Done."
