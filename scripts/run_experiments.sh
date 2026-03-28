#!/bin/bash
# D3: Run all experiments
# Usage: bash scripts/run_experiments.sh
#
# Runs trained + random baseline for each model.
# Cleans HF cache between models to avoid disk full.

set -e
BASE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$BASE_DIR"

mkdir -p configs/models outputs/logs

# ===================================================================
# Generate config
# ===================================================================
generate_config() {
    local tag=$1 name=$2 layers=$3 hidden=$4
    cat > "configs/models/${tag}.yaml" << EOF
model:
  name: "${name}"
  num_layers: ${layers}
  hidden_size: ${hidden}
  dtype: "float16"
  batch_size: 8
  max_seq_length: 512
data:
  samples_per_category: 500
  debug_samples: 50
  seed: 42
  language:
    alkhamissi_stimuli_path: "data/stimuli/language/"
prompts:
  language: 'Read the following sentence: "{text}"'
  reasoning: |
    Answer the following question.
    Question: {question}
    A) {A}  B) {B}  C) {C}  D) {D}
    Your answer is:
  emotion: 'Read the following text: "{text}"'
  tom_tomi: |
    {story}
    Question: {question}
    Your answer is:
  tom_social_iqa: |
    Context: {context}
    Question: {question}
    A) {answerA}  B) {answerB}  C) {answerC}
    Your answer is:
phase1:
  analysis_layer: -1
phase2:
  top_k_percent: 1.0
phase3:
  top_k_per_category: 500
  normalize: "zscore"
phase4:
  threshold_percentile: 95
  n_random_graphs: 100
paths:
  hidden_states_dir: "outputs/hidden_states/"
  results_dir: "outputs/results/"
  figures_dir: "outputs/figures/"
EOF
    echo "  Config: configs/models/${tag}.yaml"
}

# ===================================================================
# Helpers
# ===================================================================
cleanup_cache() {
    echo "  Cleaning HF cache..."
    rm -rf ~/.cache/huggingface/hub/models--*
    echo "  Free: $(df -h / | tail -1 | awk '{print $4}')"
}

run_one() {
    local tag=$1 config=$2 flags=$3 label=$4
    local logfile="outputs/logs/${tag}${label}.log"
    echo ""
    echo "============================================================"
    echo "  ${tag}${label}"
    echo "============================================================"
    python scripts/run_final.py --config "$config" $flags 2>&1 | tee "$logfile"
    echo "  Done: ${tag}${label}"
}

# ===================================================================
# 1. Llama-3.1-8B (base)
# ===================================================================
echo "========== Llama-3.1-8B =========="
generate_config "llama31_8b" "meta-llama/Llama-3.1-8B" 32 4096
run_one "llama31_8b" "configs/models/llama31_8b.yaml" "" ""
cleanup_cache
run_one "llama31_8b" "configs/models/llama31_8b.yaml" "--random-init" "_random"
cleanup_cache

# ===================================================================
# 2. Llama-3.1-8B-Instruct (no random, shares arch with base)
# ===================================================================
echo "========== Llama-3.1-8B-Instruct =========="
generate_config "llama31_8b_instruct" "meta-llama/Llama-3.1-8B-Instruct" 32 4096
run_one "llama31_8b_instruct" "configs/models/llama31_8b_instruct.yaml" "" ""
cleanup_cache

# ===================================================================
# 3. Llama-3.2-1B
# ===================================================================
echo "========== Llama-3.2-1B =========="
generate_config "llama32_1b" "meta-llama/Llama-3.2-1B" 16 2048
run_one "llama32_1b" "configs/models/llama32_1b.yaml" "" ""
cleanup_cache
run_one "llama32_1b" "configs/models/llama32_1b.yaml" "--random-init" "_random"
cleanup_cache

# ===================================================================
# 4. Qwen2.5-7B
# ===================================================================
echo "========== Qwen2.5-7B =========="
generate_config "qwen25_7b" "Qwen/Qwen2.5-7B" 28 3584
run_one "qwen25_7b" "configs/models/qwen25_7b.yaml" "" ""
cleanup_cache
run_one "qwen25_7b" "configs/models/qwen25_7b.yaml" "--random-init" "_random"
cleanup_cache

# ===================================================================
# 5. Supplementary (8B, reuse hidden states)
# ===================================================================
echo "========== Supplementary (8B) =========="
run_one "llama31_8b" "configs/models/llama31_8b.yaml" "--supplementary --skip-extraction" "_supplementary"

# ===================================================================
# 6. Top-k sensitivity sweep (8B, reuse hidden states)
# ===================================================================
echo "========== Top-k sweep (8B) =========="
echo "top_k,cka_full,cka_restricted" > outputs/logs/topk_sweep.csv
for k in 0.5 1.0 2.0 5.0 10.0; do
    echo "  top_k = ${k}%"
    output=$(python scripts/run_final.py \
        --config configs/models/llama31_8b.yaml \
        --skip-extraction --top-k "$k" 2>&1)
    cka_full=$(echo "$output" | grep "CKA brain predictions:" | head -1 | grep -oP '[0-9]/6')
    cka_rest=$(echo "$output" | grep "CKA restricted" | grep -oP '[0-9]/6')
    echo "${k},${cka_full},${cka_rest}" >> outputs/logs/topk_sweep.csv
done
cat outputs/logs/topk_sweep.csv

echo ""
echo "============================================================"
echo "ALL DONE"
echo "============================================================"