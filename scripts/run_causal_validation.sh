#!/bin/bash
# ===================================================================
# D3 Causal Validation Runner
# ===================================================================
#
# Prerequisites:
#   - Cached hidden states in outputs/hidden_states/{model_tag}/
#   - Phase 2 results in outputs/results/{model_tag}/phase2_localization.json
#   - Both are produced by the existing pipeline (run_final.py)
#
# Usage:
#   bash run_causal_validation.sh                  # Full run on 8B
#   bash run_causal_validation.sh --quick           # Quick test (fewer samples)
#   bash run_causal_validation.sh --random-control   # Random init control
#
# What it runs:
#   Exp 1: Ablation sweep curves (domain-specific vs random vs anti-selective)
#   Exp 2: 4×4 cross-domain ablation matrix with null distribution
#   Exp 3: Layer-specific causal tracing heatmap
#   Exp 5: Representation steering (bidirectional evidence)
#   Exp 6: Probe-direction ablation (convergent validity)
#
# Expected runtime on A100:
#   Quick mode: ~1 hour
#   Full mode:  ~6-8 hours (most time in Exp 1 sweep + Exp 2 null distribution)
#
# ===================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/.."

# Defaults
MODEL_NAME="meta-llama/Llama-3.1-8B"
MODEL_TAG="Llama-3.1-8B_n500"
MAX_EVAL=100
N_RANDOM=5
TOP_K=200
EXPERIMENTS="1,2,3,5,6"
RANDOM_INIT=""
EXTRA_ARGS=""

# Parse arguments
for arg in "$@"; do
    case $arg in
        --quick)
            MAX_EVAL=30
            N_RANDOM=3
            TOP_K=100
            EXPERIMENTS="1,2"
            ;;
        --random-control)
            MODEL_TAG="Llama-3.1-8B_n500_random"
            RANDOM_INIT="--random-init"
            ;;
        --1b)
            MODEL_NAME="meta-llama/Llama-3.2-1B"
            MODEL_TAG="Llama-3.2-1B_n500"
            ;;
        --qwen)
            MODEL_NAME="Qwen/Qwen2.5-7B"
            MODEL_TAG="Qwen2.5-7B_n500"
            ;;
        --exp=*)
            EXPERIMENTS="${arg#*=}"
            ;;
    esac
done

HS_DIR="outputs/hidden_states/${MODEL_TAG}"
RESULTS_DIR="outputs/results/${MODEL_TAG}"
LOG_FILE="outputs/logs/causal_${MODEL_TAG}.log"

mkdir -p outputs/logs

echo "============================================================"
echo "D3 Causal Validation"
echo "============================================================"
echo "  Model: ${MODEL_NAME}"
echo "  Tag: ${MODEL_TAG}"
echo "  Hidden states: ${HS_DIR}"
echo "  Results: ${RESULTS_DIR}"
echo "  Experiments: ${EXPERIMENTS}"
echo "  Max eval samples: ${MAX_EVAL}"
echo "  N random: ${N_RANDOM}"
echo "  Top-k: ${TOP_K}"
echo "  Log: ${LOG_FILE}"
echo ""

# Verify hidden states exist
if [ ! -d "${HS_DIR}" ]; then
    echo "[ERROR] Hidden states directory not found: ${HS_DIR}"
    echo "Run the main pipeline first: python scripts/run_final.py --config ..."
    exit 1
fi

# Verify Phase 2 results exist
if [ ! -f "${RESULTS_DIR}/phase2_localization.json" ]; then
    echo "[ERROR] Phase 2 results not found: ${RESULTS_DIR}/phase2_localization.json"
    echo "Run the main pipeline first."
    exit 1
fi

# Run causal validation
python scripts/causal_validation.py \
    --model-name "${MODEL_NAME}" \
    --model-dir "${HS_DIR}" \
    --results-dir "${RESULTS_DIR}" \
    --experiments "${EXPERIMENTS}" \
    --max-eval-samples ${MAX_EVAL} \
    --n-random ${N_RANDOM} \
    --top-k ${TOP_K} \
    ${RANDOM_INIT} \
    ${EXTRA_ARGS} \
    2>&1 | tee "${LOG_FILE}"

echo ""
echo "============================================================"
echo "DONE: Results in ${RESULTS_DIR}/causal_validation/"
echo "============================================================"