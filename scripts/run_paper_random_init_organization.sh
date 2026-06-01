#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON:-python}"
CONFIG="configs/models/qwen25_3b_instruct.yaml"
DOMAINS="language,reasoning,emotion,tom"
METHOD="layer_unit_abs_t"
SELECTED_K="language=200,reasoning=200,emotion=100,tom=500"
FORCE=0

usage() {
  cat <<'EOF'
Usage: scripts/run_paper_random_init_organization.sh [options]

Extracts architecture-matched random-init hidden states and runs the same
organization analysis used for the paper profile. This is the main organization
baseline for the paper: trained model vs. untrained same-architecture model.

Options:
  --config PATH        Model config. Default: configs/models/qwen25_3b_instruct.yaml
  --selected-k MAP     Domain=k map. Default: language=200,reasoning=200,emotion=100,tom=500
  --domains LIST       Domains. Default: language,reasoning,emotion,tom
  --method METHOD      Localizer method. Default: layer_unit_abs_t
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

random_tag() {
  "$PYTHON_BIN" - "$CONFIG" <<'PY'
import sys
from brainlike_eval.config import load_config, run_tag

cfg = load_config(sys.argv[1])
print(run_tag(cfg, random_init=True))
PY
}

TAG="$(random_tag)"
HIDDEN_DIR="outputs/hidden_states/${TAG}"
RESULTS_DIR="outputs/results/${TAG}"
OUT_DIR="${RESULTS_DIR}/organization_abs_t_selected"
DONE_FILE="${OUT_DIR}/organization_analysis.json"

if [[ ! -d "$HIDDEN_DIR" || "$FORCE" == "1" ]]; then
  echo "===== random-init hidden states: $TAG ====="
  "$PYTHON_BIN" -m brainlike_eval.cli extract \
    --config "$CONFIG" \
    --random-init
else
  echo "OK random-init hidden states exist: $HIDDEN_DIR"
fi

if [[ "$FORCE" != "1" && -s "$DONE_FILE" ]]; then
  echo "OK random-init organization exists: $DONE_FILE"
  exit 0
fi

echo "===== random-init organization baseline: $TAG ====="
"$PYTHON_BIN" -m brainlike_eval.cli organization \
  --hidden-states-dir "$HIDDEN_DIR" \
  --results-dir "$RESULTS_DIR" \
  --output-dir "$OUT_DIR" \
  --domains "$DOMAINS" \
  --localizer-methods "$METHOD" \
  --selected-k "$SELECTED_K"
