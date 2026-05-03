#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PHASES="all"
DEBUG=0
SKIP_DOWNLOAD=0
SKIP_EXTRACTION=0
WITH_RANDOM=0
WITH_COMPONENTS=0
COMPONENTS="residual,attention_head,attention_output,mlp_gate,mlp_intermediate"
COMPONENT_K_PERCENTS="1.0,5.0,10.0"
COMPONENT_SKIP_ABLATION=0
OUTPUTS_DIR=""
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

Paper-scale examples:
  ./reproduce.sh --model configs/models/llama31_8b.yaml --with-random
  ./reproduce.sh --all-models --with-random

Options:
  --model PATH          Run one config. Can be passed multiple times.
  --all-models          Run all configs under configs/models.
  --phases LIST         all, or comma list such as phase0,phase1,phase2,phase3,phase4.
  --debug               Use debug sample counts from config.
  --with-random         Also run architecture-matched random-init baseline.
  --with-components     Also run component-level localization/ablation.
  --component-localize-only
                        With --with-components, skip component ablation.
  --components LIST     Component list for --with-components.
  --component-k LIST    k-percent list for component experiments.
  --skip-download       Do not run download_stimuli.sh first.
  --skip-extraction     Reuse hidden states already in outputs/hidden_states.
  --outputs-dir PATH    Override config paths.outputs_dir.
  -h, --help            Show this message.
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      if [[ "${#MODELS[@]}" -eq 0 ]]; then
        MODELS=()
      fi
      MODELS+=("$2")
      shift 2
      ;;
    --all-models)
      mapfile -t MODELS < <(find "$ROOT/configs/models" -maxdepth 1 -name '*.yaml' | sort)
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

if [[ "$SKIP_DOWNLOAD" -eq 0 ]]; then
  "$ROOT/download_stimuli.sh"
fi

run_one() {
  local config="$1"
  local random_flag="$2"
  local args=(run --config "$config" --phases "$PHASES")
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
    PYTHONPATH="$ROOT/src" python -m brainlike_eval.cli "${comp_args[@]}"
  fi
}

for config in "${MODELS[@]}"; do
  if [[ "$config" != /* ]]; then
    config="$ROOT/$config"
  fi
  echo "Running trained model config: $config"
  run_one "$config" 0
  if [[ "$WITH_RANDOM" -eq 1 ]]; then
    echo "Running random-init baseline config: $config"
    run_one "$config" 1
  fi
done

echo "Reproduction run complete."
