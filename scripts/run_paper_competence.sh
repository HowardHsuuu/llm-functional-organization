#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON:-python}"
MAX_SAMPLES=100
DOMAINS="reasoning,emotion,tom"
SCORING="forced-choice"
CHOICE_NORMALIZATION="avg_logprob"
MAX_LENGTH=""
LOG_DIR="outputs/logs/paper_competence"
FORCE=0

usage() {
  cat <<'EOF'
Usage: scripts/run_paper_competence.sh [options]

Runs behavioral competence checks for all completed non-Gemma paper models.

Options:
  --max-samples N      Number of examples per domain. Default: 100
  --domains LIST      Comma-separated domains. Default: reasoning,emotion,tom
  --scoring MODE      forced-choice or generation. Default: forced-choice
  --choice-normalization MODE
                       avg_logprob or sum_logprob. Default: avg_logprob
  --max-length N      Maximum tokens for forced-choice prompt+answer. Default: model config max_seq_length
  --log-dir DIR       Directory for per-model logs. Default: outputs/logs/paper_competence
  --force             Re-run even if behavioral_competence.json already exists and is non-empty.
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
    --force)
      FORCE=1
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

valid_json() {
  local path="$1"
  [[ -s "$path" ]] && "$PYTHON_BIN" -m json.tool "$path" >/dev/null
}

competence_matches_requested_scoring() {
  local path="$1"
  "$PYTHON_BIN" - "$path" "$SCORING" "$CHOICE_NORMALIZATION" <<'PY'
import json
import sys

path, requested_scoring, requested_norm = sys.argv[1:4]
requested_scoring = requested_scoring.replace("-", "_")
payload = json.load(open(path, encoding="utf-8"))
if payload.get("scoring") != requested_scoring:
    raise SystemExit(1)
if requested_scoring == "forced_choice" and payload.get("choice_normalization") != requested_norm:
    raise SystemExit(1)
PY
}

echo "Root: $ROOT"
echo "Python: $PYTHON_BIN"
echo "Domains: $DOMAINS"
echo "Scoring: $SCORING"
echo "Choice normalization: $CHOICE_NORMALIZATION"
[[ -n "$MAX_LENGTH" ]] && echo "Max length: $MAX_LENGTH"
echo "Max samples: $MAX_SAMPLES"
echo "Logs: $LOG_DIR"
echo

run_competence() {
  local config="$1"
  local tag="$2"
  local estimate="$3"
  local out_json="outputs/results/${tag}/behavioral_competence.json"
  local log_file="${LOG_DIR}/${tag}.log"

  echo "================================================================================"
  echo "Model: $tag"
  echo "Estimate: $estimate"
  echo "Config: $config"
  echo "Output: $out_json"

  if [[ "$FORCE" -eq 0 && -s "$out_json" ]]; then
    if valid_json "$out_json"; then
      if competence_matches_requested_scoring "$out_json"; then
        echo "Skip: existing valid competence output with requested scoring. Use --force to re-run."
        return 0
      fi
      echo "Existing competence output uses different or legacy scoring: $out_json" >&2
      echo "Use --force to replace it with scoring=$SCORING normalization=$CHOICE_NORMALIZATION." >&2
      return 1
    fi
    echo "Existing competence output is non-empty but not valid JSON: $out_json" >&2
    echo "Use --force after inspecting/removing the bad file." >&2
    return 1
  fi

  if [[ ! -f "$config" ]]; then
    echo "Required config not found: $config" >&2
    return 1
  fi

  mkdir -p "$(dirname "$out_json")"
  extra_args=()
  if [[ -n "$MAX_LENGTH" ]]; then
    extra_args+=(--max-length "$MAX_LENGTH")
  fi
  "$PYTHON_BIN" -m brainlike_eval.cli competence \
    --config "$config" \
    --output "$out_json" \
    --domains "$DOMAINS" \
    --scoring "$SCORING" \
    --choice-normalization "$CHOICE_NORMALIZATION" \
    --max-samples "$MAX_SAMPLES" \
    "${extra_args[@]}" \
    2>&1 | tee "$log_file"
}

while IFS='|' read -r config tag estimate; do
  [[ -z "$config" || "$config" == \#* ]] && continue
  run_competence "$config" "$tag" "$estimate"
done <<'MODELS'
configs/models/qwen25_0p5b.yaml|Qwen2.5-0.5B_n500_prontoqa_bigtom|3-8 min
configs/models/qwen25_0p5b_instruct.yaml|Qwen2.5-0.5B-Instruct_n500_prontoqa_bigtom|3-8 min
configs/models/qwen25_1p5b.yaml|Qwen2.5-1.5B_n500_prontoqa_bigtom|5-12 min
configs/models/qwen25_1p5b_instruct.yaml|Qwen2.5-1.5B-Instruct_n500_prontoqa_bigtom|5-12 min
configs/models/qwen25_3b.yaml|Qwen2.5-3B_n500_prontoqa_bigtom|8-18 min
configs/models/qwen25_3b_instruct.yaml|Qwen2.5-3B-Instruct_n500_prontoqa_bigtom|8-18 min
configs/models/qwen25_7b.yaml|Qwen2.5-7B_n500_prontoqa_bigtom|15-35 min
configs/models/qwen25_7b_instruct.yaml|Qwen2.5-7B-Instruct_n500_prontoqa_bigtom|15-35 min
configs/models/qwen25_14b.yaml|Qwen2.5-14B_n500_prontoqa_bigtom|35-80 min
configs/models/qwen25_14b_instruct.yaml|Qwen2.5-14B-Instruct_n500_prontoqa_bigtom|35-80 min
configs/models/llama32_1b.yaml|Llama-3.2-1B_n500_prontoqa_bigtom|4-10 min
configs/models/llama32_1b_instruct.yaml|Llama-3.2-1B-Instruct_n500_prontoqa_bigtom|4-10 min
configs/models/llama32_3b.yaml|Llama-3.2-3B_n500_prontoqa_bigtom|8-18 min
configs/models/llama32_3b_instruct.yaml|Llama-3.2-3B-Instruct_n500_prontoqa_bigtom|8-18 min
configs/models/llama31_8b.yaml|Llama-3.1-8B_n500_prontoqa_bigtom|20-45 min
configs/models/llama31_8b_instruct.yaml|Llama-3.1-8B-Instruct_n500_prontoqa_bigtom|20-45 min
MODELS

echo
echo "Done. CSV files are next to each model's behavioral_competence.json."
echo "Full serial estimate: 4-9 hours, depending on GPU and cache."
