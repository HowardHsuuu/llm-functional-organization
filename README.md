# Brain-Like Eval

Clean, canonical pipeline for organization-level evaluation of LLM functional networks.

The project asks whether an LLM develops dissociable internal networks for four cognitive
domains: language, reasoning / Multiple Demand, theory of mind, and emotion.

## Pipeline

The paper pipeline is organized around cached hidden states:

1. Prepare stimuli and extract hidden states with `brainlike-eval extract` or
   `./reproduce.sh`.
2. Localize candidate substrates from the cached localizer arrays and validate
   them with explicit causal endpoints.
3. Run organization analyses from the causally selected substrates: overlap,
   layer profile, CKA geometry, RSA-style domain separation, coactivation
   topology, specificity outputs, and paper figures.

Final validation endpoints all use all-layer layer-unit localizers:

- `brainlike-eval benchmark-ablation`: target-domain benchmark ablation versus
  random controls.
- `brainlike-eval benchmark-specificity`: ablate one domain substrate and score
  all benchmark domains.
- `brainlike-eval benchmark-steering`: steer localizer directions and score all
  benchmark domains.
- `brainlike-eval organization`: compute overlap, layer profile, geometry,
  RSA-style separation, coactivation, and topology from validated substrates.
- `brainlike-eval loss-ablation`, `contrastive-ablation`, and `loss-steering`:
  loss/contrastive diagnostics on held-out localizer or analysis stimuli.

Historical one-off analyses are intentionally not included here. This repo is the clean run path.

## Quick Start

```bash
pip install -e .
```

Download the local stimuli:

```bash
./download_stimuli.sh
```

Run the framework path for one model:

```bash
brainlike-eval framework \
  --config configs/models/llama32_1b.yaml \
  --localizer-methods layer_unit_abs_t \
  --validations target,specificity,steering
```

This command extracts hidden states if needed, skips cached intermediates that
already exist, and writes validation outputs under
`outputs/results/{run_tag}/framework_layer_unit_abs_t/`. Use `--force-extract`
to refresh hidden states and `--rerun-existing` to refresh validation outputs.
It also writes post-validation organization metrics under
`outputs/results/{run_tag}/framework_layer_unit_abs_t/organization/`.

Extract hidden states only:

```bash
brainlike-eval extract --config configs/models/llama32_1b.yaml
```

Generate the paper figure set from completed validation results:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python scripts/make_paper_figures.py
```

For a quick smoke run against already cached hidden states:

```bash
./reproduce.sh --debug --skip-download
```

For a trained/random hidden-state pair:

```bash
./reproduce.sh \
  --model configs/models/llama31_8b.yaml \
  --with-random
```

For the full hidden-state matrix:

```bash
./reproduce.sh --all-models --with-random
```

For the paper-scale RTX 5090 hidden-state matrix:

```bash
./reproduce.sh --paper-5090
```

This runs Qwen2.5, LLaMA, and Gemma base/instruct configs from
`configs/model_suites/paper_5090.txt`, saves hidden-state artifacts, and
continues to the next model if one checkpoint fails or runs out of memory.

Add component-level extensions when needed:

```bash
./reproduce.sh \
  --model configs/models/llama32_1b.yaml \
  --with-components \
  --component-localize-only
```

The same validation endpoints can also be run manually from cached hidden
states. Target-domain benchmark ablation validation:

```bash
brainlike-eval benchmark-ablation \
  --config configs/models/qwen25_3b_instruct.yaml \
  --hidden-states-dir outputs/hidden_states/Qwen2.5-3B-Instruct_n500_prontoqa_bigtom \
  --results-dir outputs/results/Qwen2.5-3B-Instruct_n500_prontoqa_bigtom \
  --output-dir outputs/results/Qwen2.5-3B-Instruct_n500_prontoqa_bigtom/benchmark_ablation \
  --domains language,reasoning,emotion,tom \
  --localizer-methods layer_unit_abs_t,layer_unit_signed_t,layer_unit_dim \
  --k-values 10,50,100,200,500 \
  --n-random 20 \
  --max-eval-samples 100 \
  --max-length 1024 \
  --choice-normalization avg_logprob
```

Run the matching all-layer layer-unit steering diagnostic:

```bash
brainlike-eval loss-steering \
  --config configs/models/qwen25_3b_instruct.yaml \
  --hidden-states-dir outputs/hidden_states/Qwen2.5-3B-Instruct_n500_prontoqa_bigtom \
  --results-dir outputs/results/Qwen2.5-3B-Instruct_n500_prontoqa_bigtom \
  --output-dir outputs/results/Qwen2.5-3B-Instruct_n500_prontoqa_bigtom/loss_steering \
  --domains language,reasoning,emotion,tom \
  --localizer-methods layer_unit_abs_t \
  --k-values 10,50,100,200,500 \
  --alphas=-2,-1,-0.5,0,0.5,1,2 \
  --max-eval-samples 100 \
  --max-length 1024
```

Run cross-domain benchmark specificity for a selected localizer family. This is
the analysis that distinguishes target-over-random enrichment from functional
dissociation: it ablates a domain substrate and evaluates all four benchmark
domains.

```bash
brainlike-eval benchmark-specificity \
  --config configs/models/qwen25_3b_instruct.yaml \
  --hidden-states-dir outputs/hidden_states/Qwen2.5-3B-Instruct_n500_prontoqa_bigtom \
  --results-dir outputs/results/Qwen2.5-3B-Instruct_n500_prontoqa_bigtom \
  --output-dir outputs/results/Qwen2.5-3B-Instruct_n500_prontoqa_bigtom/benchmark_specificity_abs_t \
  --domains language,reasoning,emotion,tom \
  --localizer-methods layer_unit_abs_t \
  --k-values 10,50,100,200,500 \
  --max-eval-samples 100 \
  --max-length 1024 \
  --choice-normalization avg_logprob
```

Add a cheap layer-matched random sanity check by evaluating random ablations on
the ablated domain only:

```bash
brainlike-eval benchmark-specificity \
  --config configs/models/qwen25_3b_instruct.yaml \
  --hidden-states-dir outputs/hidden_states/Qwen2.5-3B-Instruct_n500_prontoqa_bigtom \
  --results-dir outputs/results/Qwen2.5-3B-Instruct_n500_prontoqa_bigtom \
  --output-dir outputs/results/Qwen2.5-3B-Instruct_n500_prontoqa_bigtom/benchmark_specificity_abs_t_random_target \
  --domains language,reasoning,emotion,tom \
  --localizer-methods layer_unit_abs_t \
  --k-values 10,50,100,200,500 \
  --n-random 2 \
  --random-control target \
  --max-eval-samples 100 \
  --max-length 1024
```

Run signed steering directly on labeled benchmarks. `benchmark-steering`
complements the loss-based `loss-steering` endpoint by reporting benchmark
score deltas, absolute controllability, benchmark drops, and cross-domain
specificity under each alpha.

```bash
brainlike-eval benchmark-steering \
  --config configs/models/qwen25_3b_instruct.yaml \
  --hidden-states-dir outputs/hidden_states/Qwen2.5-3B-Instruct_n500_prontoqa_bigtom \
  --results-dir outputs/results/Qwen2.5-3B-Instruct_n500_prontoqa_bigtom \
  --output-dir outputs/results/Qwen2.5-3B-Instruct_n500_prontoqa_bigtom/benchmark_steering_abs_t_cheap \
  --domains language,reasoning,emotion,tom \
  --localizer-methods layer_unit_abs_t \
  --k-values 10,50,100,200,500 \
  --alphas=-1,0,1 \
  --max-eval-samples 40 \
  --max-length 1024 \
  --choice-normalization avg_logprob
```

Run post-validation organization analysis from cached hidden states. By default,
this reads `benchmark_ablation/benchmark_ablation.json` and selects the best
target-validated substrate. Use `--selected-k` when the paper analysis chooses
domain-specific substrates from specificity or steering diagnostics.

```bash
brainlike-eval organization \
  --hidden-states-dir outputs/hidden_states/Qwen2.5-3B-Instruct_n500_prontoqa_bigtom \
  --results-dir outputs/results/Qwen2.5-3B-Instruct_n500_prontoqa_bigtom \
  --output-dir outputs/results/Qwen2.5-3B-Instruct_n500_prontoqa_bigtom/organization_abs_t_selected \
  --domains language,reasoning,emotion,tom \
  --localizer-methods layer_unit_abs_t \
  --selected-k language=50,reasoning=200,emotion=100,tom=500 \
  --skip-topology
```

Required local data:

- Language localizer CSVs at `data/stimuli/language/langloc_fmri_*.csv`.
- BigToM condition CSVs at `data/bigtom/conditions/.../stories.csv`.
- Tak et al. enVENT / crowd-enVENT CSVs at
  `data/stimuli/emotion_appraisal/enVent_{gen,val}_Data.csv`.
- ProntoQA reasoning analysis stimuli are loaded from Hugging Face at runtime.

`download_stimuli.sh` prepares all three.

## RunPod / RTX 5090 Setup

For RTX 5090 machines, use a PyTorch build with CUDA 12.8 or newer. The 5090 is
a Blackwell GPU, and older CUDA wheels can fail with `sm_120 is not compatible`
or `no kernel image is available`.

Start a persistent terminal session:

```bash
apt-get update
apt-get install -y tmux wget git
```

```bash
tmux new -s brainlike
```

Detach without stopping the job:

```text
Ctrl-b d
```

Reconnect later:

```bash
tmux attach -t brainlike
```

Basic tmux utilities:

```bash
tmux ls
tmux kill-session -t brainlike
```

Create and activate a clean conda environment:

If `conda` is not installed, install Miniconda first:

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
bash /tmp/miniconda.sh -b -p "$HOME/miniconda3"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda init bash
conda config --set auto_activate_base false
```

```bash
conda create -n brainlike python=3.10 -y
conda activate brainlike
python -m pip install --upgrade pip
```

If `conda activate` is not available in the shell:

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate brainlike
```

Install the RTX 5090-compatible PyTorch wheel first, then install this project:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

Verify that PyTorch sees the GPU and CUDA build correctly:

```bash
python - <<'PY'
import torch

print("torch", torch.__version__)
print("cuda build", torch.version.cuda)
print("cuda available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0))
    print("capability", torch.cuda.get_device_capability(0))
PY
```

Expected for RTX 5090:

```text
cuda available True
capability (12, 0)
```

Log in to Hugging Face before loading LLaMA models:

```bash
hf auth login
hf auth whoami
```

Prepare stimuli and run the first smoke test:

```bash
./download_stimuli.sh
mkdir -p outputs/logs/manual
./reproduce.sh \
  --debug \
  --model configs/models/llama32_1b.yaml \
  2>&1 | tee outputs/logs/manual/llama32_1b_extract_debug.log
```

Monitor GPU memory from another tmux pane or SSH session:

```bash
watch -n 5 nvidia-smi
```

After the smoke test passes, extract the full 1B hidden states:

```bash
./reproduce.sh \
  --model configs/models/llama32_1b.yaml
```

Run the full paper-scale hidden-state matrix after the 1B smoke test passes:

```bash
./reproduce.sh --paper-5090
```

The paper-scale runner writes one log per model under
`outputs/logs/reproduce/`, records success/failure in
`outputs/logs/reproduce/status.tsv`, clears CUDA state between model processes,
and keeps going after OOM or gated-model failures. Qwen2.5 does not provide a
1B checkpoint; the matrix uses Qwen2.5-1.5B as the nearest public size.

## Reviewer Reproduction Path

1. Install dependencies:

   ```bash
   pip install -e .
   ```

2. Prepare stimuli:

   ```bash
   ./download_stimuli.sh
   ```

3. Extract hidden states for the default model:

   ```bash
   ./reproduce.sh --model configs/models/llama32_1b.yaml
   ```

4. Extract a trained/random hidden-state pair:

   ```bash
   ./reproduce.sh --model configs/models/llama31_8b.yaml --with-random
   ```

5. Inspect artifacts:

   ```text
   outputs/results/{run_tag}/manifest.json
   outputs/hidden_states/{run_tag}/*_hidden_states.npy
   outputs/results/{run_tag}/benchmark_ablation/benchmark_ablation.json
   outputs/results/{run_tag}/benchmark_specificity*/benchmark_specificity.json
   outputs/results/{run_tag}/benchmark_steering*/benchmark_steering.json
   paper/figures/*.png
   ```

6. Regenerate paper-style figures:

   ```bash
   PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python scripts/make_paper_figures.py
   ```

The current pipeline is intentionally narrow: hidden-state extraction,
validation, organization analysis, and figure generation.

## Reasoning Analysis

The default config uses ProntoQA for reasoning analysis:

```yaml
data:
  reasoning:
    analysis_dataset: prontoqa
```

This is intended to reduce the language-comprehension confound in ARC-Challenge.
ARC remains available as an explicit comparison by setting:

```yaml
data:
  reasoning:
    analysis_dataset: arc_challenge
paths:
  tag_suffix: arc
```

The default output tag includes the analysis suffix, for example
`Llama-3.2-1B_n500_prontoqa_bigtom`, so ProntoQA/BigToM hidden states do not
overwrite ARC/remote-ToM comparison runs.

## ToM Analysis

The default config uses locally generated BigToM condition files for ToM
analysis and causal validation:

```yaml
data:
  tom:
    analysis_dataset: bigtom
```

ExploreToM + SocialIQA remains available as an explicit comparison:

```yaml
data:
  tom:
    analysis_dataset: exploretom_social_iqa
paths:
  tag_suffix: prontoqa_remote_tom
```

BigToM is the canonical path because it is already prepared by
`download_stimuli.sh`, avoids Hugging Face dataset-loader stalls, and keeps the
ToM analysis closer to belief-tracking rather than broad social commonsense.

## Extensions

Directional localizers for diagnostics:

```bash
brainlike-eval directions \
  --hidden-states-dir outputs/hidden_states/{run_tag} \
  --results-dir outputs/results/{run_tag} \
  --methods dim,mean_diff
```

This writes both a JSON summary and `directional_localization.npz` for faster
downstream analysis reuse.

Mean-pooling comparison uses extraction with a pooling override:

```bash
brainlike-eval extract \
  --config configs/models/llama32_1b.yaml \
  --pooling mean
```

Component-level localization for residual, attention, and MLP substrates:

```bash
brainlike-eval components \
  --config configs/models/llama32_1b.yaml \
  --debug \
  --components residual,attention_head,attention_output,mlp_gate,mlp_intermediate \
  --k-percents 1.0,5.0,10.0
```

Use `--skip-ablation` when you only want component localization maps.

## Emotion Localizer

The default config uses `emotion.localizer: envent_appraisal`, backed by the
official Tak et al. enVENT / crowd-enVENT CSVs from
`https://github.com/aminbana/emo-llm`. The localizer contrasts the same
`hidden_emo_text` vignettes from `enVent_gen_Data.csv` under two task prompts:
emotion inference as the target condition and first-word prediction as the
isomorphic control condition. This keeps lexical stimuli fixed and removes the
synthetic appraisal generator from the canonical path.

GoEmotions remains available as a weak baseline via
`--emotion-localizer goemotions`, but it is not the preferred localizer for
dissociation claims.

## Outputs

Each run writes to:

```text
outputs/
  hidden_states/{run_tag}/
  results/{run_tag}/
  figures/{run_tag}/
  logs/{run_tag}/
```

The results folder includes a `manifest.json` and validation outputs such as `benchmark_ablation.json`,
`benchmark_specificity.json`, and `benchmark_steering.json`. Hidden states are
stored as NumPy arrays with matching metadata JSON.
