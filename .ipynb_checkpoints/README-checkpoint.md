# Brain-Like Eval

Clean, canonical pipeline for organization-level evaluation of LLM functional networks.

The project asks whether an LLM develops dissociable internal networks for four cognitive
domains: language, reasoning / Multiple Demand, theory of mind, and emotion.

## Pipeline

- `phase0`: prepare localizer and analysis stimuli, optionally extract hidden states.
- `phase1`: contrast-based localization with top-k selection by Welch `|t|`,
  plus a parallel DIM (`|mean_target - mean_control|`) mask.
- `phase2`: representation geometry, primarily compactness and CKA.
- `phase3`: functional connectivity and graph topology.
- `phase4`: causal validation, including ablation sweeps, steering, and sigma/IC
  cross-task dissociation analysis.

Historical one-off analyses are intentionally not included here. This repo is the clean run path.

## Quick Start

```bash
pip install -e .
```

Download the local stimuli:

```bash
./download_stimuli.sh
```

Run the canonical pipeline:

```bash
./reproduce.sh --model configs/models/llama32_1b.yaml
```

Generate figures from a completed run:

```bash
brainlike-eval plot \
  --results-dir outputs/results/Llama-3.2-1B_n500_prontoqa_bigtom \
  --figures-dir outputs/figures/Llama-3.2-1B_n500_prontoqa_bigtom \
  --hidden-states-dir outputs/hidden_states/Llama-3.2-1B_n500_prontoqa_bigtom
```

Generate aggregate figures across completed Qwen runs:

```bash
brainlike-eval plot-aggregate \
  --results-root outputs/results \
  --figures-dir outputs/figures/aggregate_qwen \
  --model-prefix Qwen2.5 \
  --require-dim
```

Aggregate causal figures use domain-adaptive `k*`, selected separately for each
model/domain/localizer by the strongest target effect above matched random
ablation. Specialization/IC is then reported at that same `k*`.

For an existing run, regenerate the validated substrate artifact without rerunning
the model:

```bash
brainlike-eval substrates \
  --results-dir outputs/results/Llama-3.2-1B_n500_prontoqa_bigtom \
  --hidden-states-dir outputs/hidden_states/Llama-3.2-1B_n500_prontoqa_bigtom
```

For a quick smoke run against already cached hidden states:

```bash
./reproduce.sh --debug --skip-download --skip-extraction
```

For the trained/random pair used during development:

```bash
./reproduce.sh \
  --model configs/models/llama31_8b.yaml \
  --with-random
```

For the full model matrix:

```bash
./reproduce.sh --all-models --with-random
```

For the paper-scale RTX 5090 matrix:

```bash
./reproduce.sh --paper-5090
```

This runs Qwen2.5, LLaMA, and Gemma base/instruct configs from
`configs/model_suites/paper_5090.txt`, saves DIM/mean-difference direction
artifacts, runs residual-stream causal validation with both `t_test` and `dim`
localizers, runs component-level localization/ablation, and continues to the
next model if one checkpoint fails or runs out of memory.

Add component-level extensions when needed:

```bash
./reproduce.sh \
  --model configs/models/llama32_1b.yaml \
  --with-components \
  --component-localize-only
```

The equivalent direct CLI call is:

```bash
brainlike-eval run --config configs/models/llama31_8b.yaml --phases all
```

Run only the paper-critical causal stage from cached hidden states:

```bash
brainlike-eval causal \
  --config configs/models/llama31_8b.yaml \
  --run-tag Llama-3.1-8B_n500 \
  --experiments ablation,steering,probe,directional,caa,counterfactual \
  --localizer-methods t_test,dim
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
  --phases phase0,phase1 \
  2>&1 | tee outputs/logs/manual/llama32_1b_phase01_debug.log
```

Monitor GPU memory from another tmux pane or SSH session:

```bash
watch -n 5 nvidia-smi
```

After the smoke test passes, run the 1B pipeline:

```bash
./reproduce.sh \
  --model configs/models/llama32_1b.yaml \
  --phases phase0,phase1,phase2,phase3,phase4
```

Run the full paper-scale matrix after the 1B smoke test passes:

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

3. Run the default model:

   ```bash
   ./reproduce.sh --model configs/models/llama32_1b.yaml
   ```

4. Run a paper-scale trained/random comparison:

   ```bash
   ./reproduce.sh --model configs/models/llama31_8b.yaml --with-random
   ```

5. Inspect artifacts:

   ```text
   outputs/results/{run_tag}/manifest.json
   outputs/results/{run_tag}/phase0_data.json
   outputs/results/{run_tag}/phase1_localization.json
   outputs/results/{run_tag}/phase1_localization_artifacts.npz
   outputs/results/{run_tag}/phase2_geometry.json
   outputs/results/{run_tag}/phase3_connectivity.json
   outputs/results/{run_tag}/phase3_topology.json
   outputs/results/{run_tag}/directional_localization.json
   outputs/results/{run_tag}/directional_localization.npz
   outputs/results/{run_tag}/causal_validation/exp1_sweep.json
   outputs/results/{run_tag}/causal_validation/cross_task_matrix.json
   outputs/results/{run_tag}/causal_validation_dim/exp1_sweep.json
   outputs/results/{run_tag}/component_localization/component_localization.json
   outputs/results/{run_tag}/component_localization/component_control_means.npz
   outputs/figures/{run_tag}/fig*.png
   ```

6. Regenerate paper-style figures:

   ```bash
   brainlike-eval plot \
     --results-dir outputs/results/{run_tag} \
     --figures-dir outputs/figures/{run_tag} \
     --hidden-states-dir outputs/hidden_states/{run_tag}
   ```

7. Generate cross-model aggregate figures:

   ```bash
   brainlike-eval plot-aggregate \
     --results-root outputs/results \
     --figures-dir outputs/figures/aggregate_qwen \
     --model-prefix Qwen2.5 \
     --require-dim
   ```

The migration status against the original codebase and paper is tracked in
`docs/migration_audit.md`.

## Reasoning Analysis

The default config uses ProntoQA for reasoning analysis:

```yaml
data:
  reasoning:
    analysis_dataset: prontoqa
```

This is intended to reduce the language-comprehension confound in ARC-Challenge.
ARC remains available as a legacy appendix baseline by setting:

```yaml
data:
  reasoning:
    analysis_dataset: arc_challenge
paths:
  tag_suffix: arc
```

The default output tag includes the analysis suffix, for example
`Llama-3.2-1B_n500_prontoqa_bigtom`, so ProntoQA/BigToM hidden states do not
overwrite older ARC/remote-ToM runs.

## ToM Analysis

The default config uses locally generated BigToM condition files for ToM
analysis and causal validation:

```yaml
data:
  tom:
    analysis_dataset: bigtom
```

The older ExploreToM + SocialIQA loader remains available as a legacy baseline:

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

Directional localizers and interventions:

```bash
brainlike-eval directions \
  --hidden-states-dir outputs/hidden_states/{run_tag} \
  --results-dir outputs/results/{run_tag} \
  --methods dim,mean_diff
```

This writes both a JSON summary and `directional_localization.npz` for faster
downstream steering/evaluation reuse.

Robustness analyses:

```bash
brainlike-eval robustness \
  --hidden-states-dir outputs/hidden_states/{run_tag} \
  --results-dir outputs/results/{run_tag}
```

Phase 3 also writes an RSA control:

```text
outputs/results/{run_tag}/phase3_rsa.json
outputs/figures/{run_tag}/fig_phase3_rsa.png
```

This RSA uses analysis samples rather than localizer-selected dimensions, giving
a less circular check of whether same-domain samples form coherent
representational clusters.

Summarize a completed run:

```bash
brainlike-eval summarize \
  --results-dir outputs/results/{run_tag}
```

This prints Phase 1 t-test and DIM peaks, CKA, compactness, RSA, ablation
self-vs-random deltas, and interaction contrasts. Add `--json summary.json` to
save the parsed summary.

Mean-pooling robustness uses the same pipeline with a pooling override:

```bash
brainlike-eval run \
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
old synthetic appraisal generator from the canonical path.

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

The results folder includes a `manifest.json` and one JSON file per phase. Hidden states are
stored as NumPy arrays with matching metadata JSON.
