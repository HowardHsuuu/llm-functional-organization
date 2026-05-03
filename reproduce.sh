#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PHASES="all"
DEBUG=0
SKIP_DOWNLOAD=0
SKIP_EXTRACTION=0
WITH_RANDOM=0
WITH_COMPONENTS=0
WITH_DIRECTIONS=0
CONTINUE_ON_ERROR=0
COMPONENTS="residual,attention_head,attention_output,mlp_gate,mlp_intermediate"
COMPONENT_K_PERCENTS="1.0,5.0,10.0"
COMPONENT_SKIP_ABLATION=0
DIRECTION_METHODS="dim,mean_diff"
PHASE4_LOCALIZERS="t_test"
OUTPUTS_DIR=""
STATUS_FILE=""
MODELS=()

usage() {
  cat <<'USAGE'
Usage: ./reproduce.sh [options]

Runs the canonical project pipeline for one or more model configs.

Default:
  ./reproduce.sh
  Runs LLaMA-3.2-1B trained model, phases phase0-phase4.

Reviewer smoke test:
  ./reproduce.sh --debug --skip-extraction

Paper-scale RTX 5090 run:
  ./reproduce.sh --paper-5090

Options:
  --model PATH              Run one config. Can be passed multiple times.
  --model-suite PATH        Read model config paths from a newline-delimited file.
  --paper-5090              Run the Qwen/LLaMA/Gemma base+instruct suite for RTX 5090.
  --all-models              Run all configs under configs/models.
  --phases LIST             all, or comma list such as phase0,phase1,phase2,phase3,phase4.
  --debug                   Use debug sample counts from config.
  --with-random             Also run architecture-matched random-init baseline.
  --with-directions         Save DIM and mean-difference direction artifacts.
  --direction-methods LIST  Direction methods for --with-directions.
  --phase4-localizers LIST  Localizer methods for causal validation, e.g. t_test,dim.
  --with-components         Also run component-level localization/ablation.
  --component-localize-only With --with-components, skip component ablation.
  --components LIST         Component list for --with-components.
  --component-k LIST        k-percent list for component experiments.
  --continue-on-error       Record a failed model and continue with the next one.
  --fail-fast               Stop after the first failed model.
  --status-file PATH        TSV status file. Default: outputs/logs/reproduce/status.tsv.
  --skip-download           Do not run download_stimuli.sh first.
  --skip-extraction         Reuse hidden states already in outputs/hidden_states.
  --outputs-dir PATH        Override config paths.outputs_dir.
  -h, --help                Show this message.
USAGE
}

add_model_suite() {
  local suite="$1"
  if [[ "$suite" != /* ]]; then
    suite="$ROOT/$suite"
  fi
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%%#*}"
    line="${line#"${line%%[![:space:]]*}"}"
    line="${line%"${line##*[![:space:]]}"}"
    if [[ -n "$line" ]]; then
      MODELS+=("$line")
    fi
  done < "$suite"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      MODELS+=("$2")
      shift 2
      ;;
    --model-suite)
      add_model_suite "$2"
      CONTINUE_ON_ERROR=1
      shift 2
      ;;
    --paper-5090)
      add_model_suite "configs/model_suites/paper_5090.txt"
      WITH_DIRECTIONS=1
      WITH_COMPONENTS=1
      PHASE4_LOCALIZERS="t_test,dim"
      CONTINUE_ON_ERROR=1
      shift
      ;;
    --all-models)
      mapfile -t MODELS < <(find "$ROOT/configs/models" -maxdepth 1 -name '*.yaml' | sort)
      CONTINUE_ON_ERROR=1
      shift
      ;;
    --phases)
      PHASES="$2"
      shift 2
      ;;
    --debug)
      DEBUG=1
      shift
      ;;
    --with-random)
      WITH_RANDOM=1
      shift
      ;;
    --with-directions)
      WITH_DIRECTIONS=1
      shift
      ;;
    --direction-methods)
      DIRECTION_METHODS="$2"
      shift 2
      ;;
    --phase4-localizers)
      PHASE4_LOCALIZERS="$2"
      shift 2
      ;;
    --with-components)
      WITH_COMPONENTS=1
      shift
      ;;
    --component-localize-only)
      COMPONENT_SKIP_ABLATION=1
      shift
      ;;
    --components)
      COMPONENTS="$2"
      shift 2
      ;;
    --component-k)
      COMPONENT_K_PERCENTS="$2"
      shift 2
      ;;
    --continue-on-error)
      CONTINUE_ON_ERROR=1
      shift
      ;;
    --fail-fast)
      CONTINUE_ON_ERROR=0
      shift
      ;;
    --status-file)
      STATUS_FILE="$2"
      shift 2
      ;;
    --skip-download)
      SKIP_DOWNLOAD=1
      shift
      ;;
    --skip-extraction)
      SKIP_EXTRACTION=1
      shift
      ;;
    --outputs-dir)
      OUTPUTS_DIR="$2"
      shift 2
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

if [[ "${#MODELS[@]}" -eq 0 ]]; then
  MODELS=("configs/models/llama32_1b.yaml")
fi

effective_outputs_dir() {
  if [[ -n "$OUTPUTS_DIR" ]]; then
    echo "$OUTPUTS_DIR"
  else
    echo "$ROOT/outputs"
  fi
}

if [[ -z "$STATUS_FILE" ]]; then
  STATUS_FILE="$(effective_outputs_dir)/logs/reproduce/status.tsv"
fi
mkdir -p "$(dirname "$STATUS_FILE")"
if [[ ! -f "$STATUS_FILE" ]]; then
  printf "timestamp\tconfig\tvariant\tstatus\tseconds\tlog\n" > "$STATUS_FILE"
fi

if [[ "$SKIP_DOWNLOAD" -eq 0 ]]; then
  "$ROOT/download_stimuli.sh"
fi

run_tag_for() {
  local config="$1"
  local random_flag="$2"
  PYTHONPATH="$ROOT/src" python - "$config" "$DEBUG" "$random_flag" <<'PY'
import sys
from brainlike_eval.config import load_config, run_tag

config = load_config(sys.argv[1])
debug = sys.argv[2] == "1"
random_init = sys.argv[3] == "1"
print(run_tag(config, debug=debug, random_init=random_init))
PY
}

clear_accelerator() {
  PYTHONPATH="$ROOT/src" python - <<'PY'
import gc

gc.collect()
try:
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
except Exception:
    pass
PY
}

summarize_if_present() {
  local results_dir="$1"
  if [[ -f "$results_dir/manifest.json" ]]; then
    PYTHONPATH="$ROOT/src" python -m brainlike_eval.cli summarize \
      --results-dir "$results_dir" \
      --json "$results_dir/summary.json"
  fi
}

run_one() {
  local config="$1"
  local random_flag="$2"
  local args=(run --config "$config" --phases "$PHASES" --phase4-localizers "$PHASE4_LOCALIZERS")
  if [[ "$DEBUG" -eq 1 ]]; then
    args+=(--debug)
  fi
  if [[ "$SKIP_EXTRACTION" -eq 1 ]]; then
    args+=(--skip-extraction)
  fi
  if [[ -n "$OUTPUTS_DIR" ]]; then
    args+=(--outputs-dir "$OUTPUTS_DIR")
  fi
  if [[ "$random_flag" -eq 1 ]]; then
    args+=(--random-init)
  fi

  PYTHONPATH="$ROOT/src" python -m brainlike_eval.cli "${args[@]}"

  local tag
  tag="$(run_tag_for "$config" "$random_flag")"
  local out_root
  out_root="$(effective_outputs_dir)"
  local results_dir="$out_root/results/$tag"
  local hidden_dir="$out_root/hidden_states/$tag"

  if [[ "$WITH_DIRECTIONS" -eq 1 ]]; then
    PYTHONPATH="$ROOT/src" python -m brainlike_eval.cli directions \
      --hidden-states-dir "$hidden_dir" \
      --results-dir "$results_dir" \
      --methods "$DIRECTION_METHODS"
  fi

  if [[ "$WITH_COMPONENTS" -eq 1 ]]; then
    local comp_args=(components --config "$config" --components "$COMPONENTS" --k-percents "$COMPONENT_K_PERCENTS")
    if [[ "$DEBUG" -eq 1 ]]; then
      comp_args+=(--debug)
    fi
    if [[ "$random_flag" -eq 1 ]]; then
      comp_args+=(--random-init)
    fi
    if [[ "$COMPONENT_SKIP_ABLATION" -eq 1 ]]; then
      comp_args+=(--skip-ablation)
    fi
    if [[ -n "$OUTPUTS_DIR" ]]; then
      comp_args+=(--outputs-dir "$OUTPUTS_DIR")
    fi
    PYTHONPATH="$ROOT/src" python -m brainlike_eval.cli "${comp_args[@]}"
  fi

  summarize_if_present "$results_dir"
}

run_logged() {
  local config="$1"
  local random_flag="$2"
  local variant="trained"
  if [[ "$random_flag" -eq 1 ]]; then
    variant="random"
  fi
  if [[ "$config" != /* ]]; then
    config="$ROOT/$config"
  fi

  local log_dir
  log_dir="$(effective_outputs_dir)/logs/reproduce"
  mkdir -p "$log_dir"
  local stamp
  stamp="$(date +%Y%m%d_%H%M%S)"
  local name
  name="$(basename "$config" .yaml)"
  local log="$log_dir/${stamp}__${name}__${variant}.log"
  local start
  start="$(date +%s)"

  echo "Running $variant model config: $config"
  set +e
  run_one "$config" "$random_flag" 2>&1 | tee "$log"
  local status="${PIPESTATUS[0]}"
  set -e

  local end
  end="$(date +%s)"
  local seconds=$((end - start))
  clear_accelerator || true

  if [[ "$status" -eq 0 ]]; then
    printf "%s\t%s\t%s\tok\t%s\t%s\n" "$(date -Iseconds)" "$config" "$variant" "$seconds" "$log" >> "$STATUS_FILE"
  else
    printf "%s\t%s\t%s\tfailed_%s\t%s\t%s\n" "$(date -Iseconds)" "$config" "$variant" "$status" "$seconds" "$log" >> "$STATUS_FILE"
    echo "Run failed for $config ($variant), exit code $status. Log: $log" >&2
    if [[ "$CONTINUE_ON_ERROR" -eq 0 ]]; then
      exit "$status"
    fi
  fi
}

for config in "${MODELS[@]}"; do
  run_logged "$config" 0
  if [[ "$WITH_RANDOM" -eq 1 ]]; then
    run_logged "$config" 1
  fi
done

echo "Reproduction run complete. Status: $STATUS_FILE"
