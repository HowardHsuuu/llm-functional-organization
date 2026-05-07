#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON:-python}"
MAX_SAMPLES=100
DOMAINS="language,reasoning,emotion,tom"
SAMPLE_SOURCE="benchmark"
SCORING="forced-choice"
CHOICE_NORMALIZATION="avg_logprob"
MAX_LENGTH="1024"
LOG_DIR="outputs/logs/paper_competence"
FORCE=0
FAIL_FAST=0
STATUS_FILE=""

usage() {
  cat <<'EOF'
Usage: scripts/run_paper_competence.sh [options]

Runs behavioral competence checks for all configured paper models.

Options:
  --max-samples N      Number of examples per domain. Default: 100
  --domains LIST      Comma-separated domains. Default: language,reasoning,emotion,tom
  --sample-source SRC  benchmark or analysis. Default: benchmark
  --scoring MODE      forced-choice or generation. Default: forced-choice
  --choice-normalization MODE
                       avg_logprob or sum_logprob. Default: avg_logprob
  --max-length N      Maximum tokens for forced-choice prompt+answer. Default: 1024
  --log-dir DIR       Directory for per-model logs. Default: outputs/logs/paper_competence
  --status-file PATH  TSV status file. Default: LOG_DIR/status.tsv
  --force             Re-run even if behavioral_competence.json already exists and is non-empty.
  --fail-fast         Stop after the first failed model. Default: continue and report failures.
  -h, --help          Show this help message.

Environment:
  PYTHON              Python executable. Default: python
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --max-samples)
      MAX_SAMPLES="$2"
      shift 2
      ;;
    --domains)
      DOMAINS="$2"
      shift 2
      ;;
    --sample-source)
      SAMPLE_SOURCE="$2"
      shift 2
      ;;
    --scoring)
      SCORING="$2"
      shift 2
      ;;
    --choice-normalization)
      CHOICE_NORMALIZATION="$2"
      shift 2
      ;;
    --max-length)
      MAX_LENGTH="$2"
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
  printf "timestamp\tconfig\tmodel\tstatus\texit_code\tseconds\tlog\tmessage\n" > "$STATUS_FILE"
fi

FAILED_MODELS=()

valid_json() {
  local path="$1"
  [[ -s "$path" ]] && "$PYTHON_BIN" -m json.tool "$path" >/dev/null
}

competence_matches_requested_scoring() {
  local path="$1"
  "$PYTHON_BIN" - "$path" "$SCORING" "$CHOICE_NORMALIZATION" "$SAMPLE_SOURCE" "$DOMAINS" <<'PY'
import json
import sys

path, requested_scoring, requested_norm, requested_source, requested_domains = sys.argv[1:6]
requested_scoring = requested_scoring.replace("-", "_")
payload = json.load(open(path, encoding="utf-8"))
if payload.get("scoring") != requested_scoring:
    raise SystemExit(1)
if payload.get("sample_source") != requested_source:
    raise SystemExit(1)
if requested_scoring == "forced_choice" and payload.get("choice_normalization") != requested_norm:
    raise SystemExit(1)
wanted = {domain.strip() for domain in requested_domains.split(",") if domain.strip()}
have = set((payload.get("domains") or {}).keys())
if have != wanted:
    raise SystemExit(1)
PY
}

echo "Root: $ROOT"
echo "Python: $PYTHON_BIN"
echo "Domains: $DOMAINS"
echo "Sample source: $SAMPLE_SOURCE"
echo "Scoring: $SCORING"
echo "Choice normalization: $CHOICE_NORMALIZATION"
echo "Max length: $MAX_LENGTH"
echo "Max samples: $MAX_SAMPLES"
echo "Logs: $LOG_DIR"
echo "Status: $STATUS_FILE"
echo "Failure policy: $([[ "$FAIL_FAST" -eq 1 ]] && echo fail-fast || echo continue-on-error)"
echo

record_status() {
  local config="$1"
  local tag="$2"
  local status="$3"
  local exit_code="$4"
  local seconds="$5"
  local log_file="$6"
  local message="$7"
  message="${message//$'\t'/ }"
  message="${message//$'\n'/ }"
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
    "$(date -Iseconds)" "$config" "$tag" "$status" "$exit_code" "$seconds" "$log_file" "$message" \
    >> "$STATUS_FILE"
}

run_competence() {
  local config="$1"
  local tag="$2"
  local out_json="outputs/results/${tag}/behavioral_competence.json"
  local log_file="${LOG_DIR}/${tag}.log"
  local started
  started="$(date +%s)"

  echo "================================================================================"
  echo "Model: $tag"
  echo "Config: $config"
  echo "Output: $out_json"

  if [[ "$FORCE" -eq 0 && -s "$out_json" ]]; then
    if valid_json "$out_json"; then
      if competence_matches_requested_scoring "$out_json"; then
        echo "Skip: existing valid competence output with requested scoring. Use --force to re-run."
        record_status "$config" "$tag" "skipped" 0 "$(( $(date +%s) - started ))" "$log_file" "existing valid output"
        return 0
      fi
      echo "Existing competence output uses different or legacy source/scoring: $out_json" >&2
      echo "Use --force to replace it with sample_source=$SAMPLE_SOURCE scoring=$SCORING normalization=$CHOICE_NORMALIZATION." >&2
      record_status "$config" "$tag" "failed" 1 "$(( $(date +%s) - started ))" "$log_file" "existing output uses different or legacy source/scoring"
      return 1
    fi
    echo "Existing competence output is non-empty but not valid JSON: $out_json" >&2
    echo "Use --force after inspecting/removing the bad file." >&2
    record_status "$config" "$tag" "failed" 1 "$(( $(date +%s) - started ))" "$log_file" "existing output is non-empty invalid JSON"
    return 1
  fi

  if [[ ! -f "$config" ]]; then
    echo "Required config not found: $config" >&2
    record_status "$config" "$tag" "failed" 1 "$(( $(date +%s) - started ))" "$log_file" "required config not found"
    return 1
  fi

  mkdir -p "$(dirname "$out_json")"
  extra_args=()
  if [[ -n "$MAX_LENGTH" ]]; then
    extra_args+=(--max-length "$MAX_LENGTH")
  fi
  set +e
  "$PYTHON_BIN" -m brainlike_eval.cli competence \
    --config "$config" \
    --output "$out_json" \
    --domains "$DOMAINS" \
    --sample-source "$SAMPLE_SOURCE" \
    --scoring "$SCORING" \
    --choice-normalization "$CHOICE_NORMALIZATION" \
    --max-samples "$MAX_SAMPLES" \
    "${extra_args[@]}" \
    2>&1 | tee "$log_file"
  local exit_code="${PIPESTATUS[0]}"
  set -e

  local elapsed="$(( $(date +%s) - started ))"
  if [[ "$exit_code" -eq 0 ]]; then
    record_status "$config" "$tag" "ok" 0 "$elapsed" "$log_file" "completed"
    return 0
  fi
  record_status "$config" "$tag" "failed" "$exit_code" "$elapsed" "$log_file" "competence command failed"
  return "$exit_code"
}

while IFS='|' read -r config tag; do
  [[ -z "$config" || "$config" == \#* ]] && continue
  if run_competence "$config" "$tag"; then
    :
  else
    exit_code="$?"
    FAILED_MODELS+=("${tag}:${exit_code}")
    echo "FAILED: $tag (exit $exit_code). Continuing to next model." >&2
    if [[ "$FAIL_FAST" -eq 1 ]]; then
      echo "Stopping because --fail-fast was requested." >&2
      exit "$exit_code"
    fi
  fi
done <<'MODELS'
configs/models/qwen25_0p5b.yaml|Qwen2.5-0.5B_n500_prontoqa_bigtom
configs/models/qwen25_0p5b_instruct.yaml|Qwen2.5-0.5B-Instruct_n500_prontoqa_bigtom
configs/models/qwen25_1p5b.yaml|Qwen2.5-1.5B_n500_prontoqa_bigtom
configs/models/qwen25_1p5b_instruct.yaml|Qwen2.5-1.5B-Instruct_n500_prontoqa_bigtom
configs/models/qwen25_3b.yaml|Qwen2.5-3B_n500_prontoqa_bigtom
configs/models/qwen25_3b_instruct.yaml|Qwen2.5-3B-Instruct_n500_prontoqa_bigtom
configs/models/qwen25_7b.yaml|Qwen2.5-7B_n500_prontoqa_bigtom
configs/models/qwen25_7b_instruct.yaml|Qwen2.5-7B-Instruct_n500_prontoqa_bigtom
configs/models/qwen25_14b.yaml|Qwen2.5-14B_n500_prontoqa_bigtom
configs/models/qwen25_14b_instruct.yaml|Qwen2.5-14B-Instruct_n500_prontoqa_bigtom
configs/models/llama32_1b.yaml|Llama-3.2-1B_n500_prontoqa_bigtom
configs/models/llama32_1b_instruct.yaml|Llama-3.2-1B-Instruct_n500_prontoqa_bigtom
configs/models/llama32_3b.yaml|Llama-3.2-3B_n500_prontoqa_bigtom
configs/models/llama32_3b_instruct.yaml|Llama-3.2-3B-Instruct_n500_prontoqa_bigtom
configs/models/llama31_8b.yaml|Llama-3.1-8B_n500_prontoqa_bigtom
configs/models/llama31_8b_instruct.yaml|Llama-3.1-8B-Instruct_n500_prontoqa_bigtom
configs/models/gemma3_1b.yaml|gemma-3-1b-pt_n500_prontoqa_bigtom
configs/models/gemma3_1b_it.yaml|gemma-3-1b-it_n500_prontoqa_bigtom
configs/models/gemma3_4b.yaml|gemma-3-4b-pt_n500_prontoqa_bigtom
configs/models/gemma3_4b_it.yaml|gemma-3-4b-it_n500_prontoqa_bigtom
configs/models/gemma3_12b.yaml|gemma-3-12b-pt_n500_prontoqa_bigtom
configs/models/gemma3_12b_it.yaml|gemma-3-12b-it_n500_prontoqa_bigtom
configs/models/gemma4_e2b.yaml|gemma-4-E2B_n500_prontoqa_bigtom
configs/models/gemma4_e2b_it.yaml|gemma-4-E2B-it_n500_prontoqa_bigtom
configs/models/gemma4_e4b.yaml|gemma-4-E4B_n500_prontoqa_bigtom
configs/models/gemma4_e4b_it.yaml|gemma-4-E4B-it_n500_prontoqa_bigtom
configs/models/gpt_oss_20b.yaml|gpt-oss-20b_n500_prontoqa_bigtom
MODELS

echo
echo "Done. CSV files are next to each model's behavioral_competence.json."
if [[ "${#FAILED_MODELS[@]}" -gt 0 ]]; then
  echo
  echo "Failed models:"
  printf "  %s\n" "${FAILED_MODELS[@]}"
  echo "See status file: $STATUS_FILE"
  exit 1
fi
