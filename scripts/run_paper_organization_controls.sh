#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON:-python}"
CONFIG="configs/models/qwen25_3b_instruct.yaml"
TAG="Qwen2.5-3B-Instruct_n500_prontoqa_bigtom"
DOMAINS="language,reasoning,emotion,tom"
METHOD="layer_unit_abs_t"
SELECTED_K="language=200,reasoning=200,emotion=100,tom=500"
CONTROLS="label_shuffle,random_substrate"
N_RANDOM=1000
N_PER_DOMAIN=100
SEED=42
RUN_TRAINED_CONTROLS=1
RUN_RANDOM_INIT=0
FORCE=0

usage() {
  cat <<'EOF'
Usage: scripts/run_paper_organization_controls.sh [options]

Runs organization sanity controls from cached hidden states:
  1. label-shuffle RSA null
  2. matched random-substrate null

Optionally also extracts a random-init model and runs the same organization
metrics as an untrained-architecture baseline.

Options:
  --config PATH        Model config. Default: configs/models/qwen25_3b_instruct.yaml
  --tag TAG            Trained run tag. Default: Qwen2.5-3B-Instruct_n500_prontoqa_bigtom
  --selected-k MAP     Domain=k map. Default: language=200,reasoning=200,emotion=100,tom=500
  --domains LIST       Domains. Default: language,reasoning,emotion,tom
  --method METHOD      Localizer method. Default: layer_unit_abs_t
  --controls LIST      Controls. Default: label_shuffle,random_substrate
  --n-random N         Number of label permutations / random substrates. Default: 1000
  --n-per-domain N     RSA samples per domain; use 0 for all cached samples. Default: 100
  --seed N             Random seed. Default: 42
  --skip-trained-controls
                       Do not run trained-model organization-controls.
  --run-random-init    Extract random-init hidden states and run organization baseline.
  --force              Re-run outputs even if target files already exist.
  -h, --help           Show this help.

Environment:
  PYTHON               Python executable. Default: python
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      CONFIG="$2"
      shift 2
      ;;
    --tag)
      TAG="$2"
      shift 2
      ;;
    --selected-k)
      SELECTED_K="$2"
      shift 2
      ;;
    --domains)
      DOMAINS="$2"
      shift 2
      ;;
    --method)
      METHOD="$2"
      shift 2
      ;;
    --controls)
      CONTROLS="$2"
      shift 2
      ;;
    --n-random)
      N_RANDOM="$2"
      shift 2
      ;;
    --n-per-domain)
      N_PER_DOMAIN="$2"
      shift 2
      ;;
    --seed)
      SEED="$2"
      shift 2
      ;;
    --skip-trained-controls)
      RUN_TRAINED_CONTROLS=0
      shift
      ;;
    --run-random-init)
      RUN_RANDOM_INIT=1
      shift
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

run_trained_controls() {
  local hidden_dir="outputs/hidden_states/${TAG}"
  local results_dir="outputs/results/${TAG}"
  local out_dir="${results_dir}/organization_controls_abs_t_selected"
  local done_file="${out_dir}/organization_controls_summary.csv"

  if [[ ! -d "$hidden_dir" ]]; then
    echo "Missing trained hidden states: $hidden_dir" >&2
    return 1
  fi
  if [[ "$FORCE" != "1" && -s "$done_file" ]]; then
    echo "OK trained organization controls exist: $done_file"
    return 0
  fi
  echo "===== trained organization controls: $TAG ====="
  "$PYTHON_BIN" -m brainlike_eval.cli organization-controls \
    --hidden-states-dir "$hidden_dir" \
    --results-dir "$results_dir" \
    --output-dir "$out_dir" \
    --domains "$DOMAINS" \
    --localizer-methods "$METHOD" \
    --selected-k "$SELECTED_K" \
    --controls "$CONTROLS" \
    --n-random "$N_RANDOM" \
    --n-per-domain "$N_PER_DOMAIN" \
    --seed "$SEED"
}

random_tag() {
  "$PYTHON_BIN" - "$CONFIG" <<'PY'
import sys
from brainlike_eval.config import load_config, run_tag
cfg = load_config(sys.argv[1])
print(run_tag(cfg, random_init=True))
PY
}

run_random_init_baseline() {
  local tag
  tag="$(random_tag)"
  local hidden_dir="outputs/hidden_states/${tag}"
  local results_dir="outputs/results/${tag}"
  local out_dir="${results_dir}/organization_abs_t_selected"
  local done_file="${out_dir}/organization_analysis.json"

  if [[ ! -d "$hidden_dir" || "$FORCE" == "1" ]]; then
    echo "===== random-init hidden states: $tag ====="
    "$PYTHON_BIN" -m brainlike_eval.cli extract \
      --config "$CONFIG" \
      --random-init
  else
    echo "OK random-init hidden states exist: $hidden_dir"
  fi

  if [[ "$FORCE" != "1" && -s "$done_file" ]]; then
    echo "OK random-init organization exists: $done_file"
    return 0
  fi
  echo "===== random-init organization baseline: $tag ====="
  "$PYTHON_BIN" -m brainlike_eval.cli organization \
    --hidden-states-dir "$hidden_dir" \
    --results-dir "$results_dir" \
    --output-dir "$out_dir" \
    --domains "$DOMAINS" \
    --localizer-methods "$METHOD" \
    --selected-k "$SELECTED_K"
}

if [[ "$RUN_TRAINED_CONTROLS" == "1" ]]; then
  run_trained_controls
fi

if [[ "$RUN_RANDOM_INIT" == "1" ]]; then
  run_random_init_baseline
fi

