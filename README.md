# Brain-Like Eval

Clean pipeline for organization-level brain--LLM comparison.

The project asks a functional-organization question, not a scalar ranking
question: after neuroscience-inspired localizers identify candidate model
substrates, and interventions show that those substrates matter for behavior,
what kind of domain profile do they form across language, reasoning / Multiple
Demand, Theory of Mind, and emotion appraisal?

## Canonical Pipeline

The paper path is intentionally narrow:

1. `brainlike-eval extract` prepares stimuli and caches localizer/analysis
   hidden states.
2. `brainlike-eval benchmark-specificity` ablates a localized substrate and
   scores all benchmark domains, yielding target effects and off-target
   specificity profiles.
3. `brainlike-eval organization` computes geometry, overlap, RSA-style domain
   separation, and layer/depth profiles from selected substrate sizes.
4. `scripts/run_paper_random_init_organization.sh` runs the same organization
   analysis on an architecture-matched random-init baseline.
5. `scripts/make_paper_figures.py` regenerates the current paper figures into
   `paper/figures/`.

Localizers are model-side neural analogues. The current paper uses all-layer
layer-unit localizers, especially `layer_unit_abs_t`, because that is the
closest analogue to contrast-selective fROI-style localization. Other substrate
definitions can be added later, but they should be interpreted as different
neural analogues, not mixed into the same claim without care.

## Install

```bash
pip install -e .
```

Prepare local stimuli:

```bash
./download_stimuli.sh
```

## Main Commands

Extract hidden states for one model:

```bash
brainlike-eval extract \
  --config configs/models/qwen25_3b_instruct.yaml
```

Run benchmark specificity:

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

Run organization analysis after choosing one substrate size per domain:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python scripts/select_organization_k.py \
  outputs/results/Qwen2.5-3B-Instruct_n500_prontoqa_bigtom/benchmark_specificity_abs_t/benchmark_specificity_summary.csv \
  --method layer_unit_abs_t \
  --explain
```

The selector first requires a non-trivial self-domain effect
(`target_drop >= 0.1` or `accuracy_drop >= 0.05`), then prefers cleaner
off-target specificity. This avoids selecting k values whose IC is positive
only because off-target drops are negative.

```bash
brainlike-eval organization \
  --hidden-states-dir outputs/hidden_states/Qwen2.5-3B-Instruct_n500_prontoqa_bigtom \
  --results-dir outputs/results/Qwen2.5-3B-Instruct_n500_prontoqa_bigtom \
  --output-dir outputs/results/Qwen2.5-3B-Instruct_n500_prontoqa_bigtom/organization_abs_t_selected \
  --domains language,reasoning,emotion,tom \
  --localizer-methods layer_unit_abs_t \
  --selected-k language=200,reasoning=200,emotion=100,tom=500
```

Regenerate paper figures:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python scripts/make_paper_figures.py
```

By default this clears generated files in `paper/figures/` first and writes only
the PDFs used by the paper. Set `PAPER_SAVE_PNG=1` for PNG previews and
`PAPER_WRITE_SOURCE_TABLES=1` for exported source tables.

Run the architecture-matched random-init organization baseline used by the paper:

```bash
scripts/run_paper_random_init_organization.sh
```

## Framework Wrapper

The wrapper skips cached hidden states and existing validation outputs:

```bash
brainlike-eval framework \
  --config configs/models/qwen25_3b_instruct.yaml \
  --steps hidden-states,validation \
  --validations specificity \
  --localizer-methods layer_unit_abs_t
```

To include organization in the wrapper, provide selected domain sizes:

```bash
brainlike-eval framework \
  --config configs/models/qwen25_3b_instruct.yaml \
  --steps all \
  --validations specificity \
  --localizer-methods layer_unit_abs_t \
  --selected-k language=200,reasoning=200,emotion=100,tom=500
```

## Competence Diagnostics

Competence is a claim-strength modifier, not a substrate-existence gate.
Evaluate benchmark competence with forced-choice conditional likelihood:

```bash
brainlike-eval competence \
  --config configs/models/qwen25_3b_instruct.yaml \
  --output outputs/results/Qwen2.5-3B-Instruct_n500_prontoqa_bigtom/behavioral_competence.json \
  --domains language,reasoning,emotion,tom \
  --sample-source benchmark \
  --scoring forced-choice \
  --choice-normalization avg_logprob
```

Low benchmark accuracy means insufficient evidence for a strong behavioral
competence claim. It does not, by itself, prove that the model lacks a relevant
causally active substrate.

## Current Paper Figure Inputs

The figure script expects the main-profile inputs:

```text
outputs/results/Qwen2.5-3B-Instruct_n500_prontoqa_bigtom/
  benchmark_specificity_abs_t/benchmark_specificity_summary.csv
  organization_abs_t_selected/organization_analysis.json
  organization_abs_t_selected/organization_substrates.csv
  organization_abs_t_selected/organization_relations.csv
outputs/results/Qwen2.5-3B-Instruct_n500_prontoqa_bigtom_random/
  organization_abs_t_selected/organization_analysis.json
  organization_abs_t_selected/organization_relations.csv
```

Set these environment variables to regenerate figures for another main profile
after running organization:

```bash
PAPER_CASE_MODEL=Qwen2.5-3B-Instruct \
PAPER_K_LANGUAGE=200 \
PAPER_K_REASONING=200 \
PAPER_K_EMOTION=100 \
PAPER_K_TOM=500 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python scripts/make_paper_figures.py
```

## RunPod Notes

For RTX 5090 machines, install a PyTorch build with CUDA 12.8 or newer:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

Use `tmux` for long jobs:

```bash
tmux new -s brainlike
tmux attach -t brainlike
```

Monitor running jobs:

```bash
pgrep -af "brainlike-eval|brainlike_eval.cli"
nvidia-smi
```

## Data Defaults

- Language uses BLiMP-style minimal-pair benchmark evaluation.
- Reasoning defaults to ProntoQA / ARC-style forced choice depending on config.
- ToM defaults to BigToM / ExploreToM-style forced choice depending on config.
- Emotion defaults to the enVENT appraisal localizer. GoEmotions remains
  available as an explicit weaker baseline with `--emotion-localizer goemotions`.

## Outputs

Each run writes under:

```text
outputs/
  hidden_states/{run_tag}/
  results/{run_tag}/
  logs/{run_tag}/
```

Paper figures are generated under:

```text
paper/figures/fig1_framework.png
paper/figures/fig2_behavior_causal_validation.pdf
paper/figures/fig3_four_domain_organization_profile.pdf
paper/figures/fig4_domain_relation_analysis.pdf
```
