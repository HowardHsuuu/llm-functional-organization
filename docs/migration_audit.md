# Migration Audit

This audit maps the legacy codebase to the clean project and the current paper.
It is intentionally conservative: only analyses that support the paper's
canonical claims or reviewer reproduction path belong in the clean pipeline.

## Paper-Critical And Ported

- Unified project entrypoints: `download_stimuli.sh`, `reproduce.sh`, and
  `brainlike-eval run`.
- Four localizer domains: language, reasoning / Multiple Demand, emotion, and
  theory of mind.
- Official Tak et al. enVENT / crowd-enVENT appraisal-vignette CSVs as the
  canonical emotion localizer. GoEmotions remains available only as a baseline.
- ProntoQA as the canonical reasoning analysis set, with ARC-Challenge retained
  only as a legacy appendix baseline.
- Local BigToM conditions as the canonical ToM analysis set. ExploreToM and
  SocialIQA remain legacy baselines because their Hugging Face loaders are slow
  and the task mixes belief tracking with broader social commonsense.
- Scale 1 residual-stream localization with top-k selection by `|t|`.
- Scale 2 CKA geometry, restricted CKA, compactness, and layerwise CKA.
- Scale 3 connectivity and topology summaries.
- Scale 3 RSA on analysis samples as a less circular companion to the
  selected-dimension co-activation graph.
- Full residual-stream Scale 4 suite: ablation sweep, anti-selective control,
  random-k controls, layer tracing, steering, probe ablation, DIM/LEACE-style
  directional ablation, CAA steering, and counterfactual patching.
- Cross-task matrix, fragility-normalized sigma, interaction contrast,
  bootstrap confidence intervals, permutation p-values, and adaptive-k helper.
- Robustness modules: top-k sensitivity, split-half CKA, CKA permutation,
  Scale 3 threshold/sample sensitivity, downsampling, IoU chance baseline, and
  metric-comparison diagnostics.
- Component-level localization and ablation for residual stream, attention
  heads, attention output, MLP gate, and MLP intermediate activations.
- Paper/reviewer plotting entrypoint: `brainlike-eval plot`.
- Model configs for LLaMA-3.2-1B, LLaMA-3.1-8B, LLaMA-3.1-8B-Instruct, and
  Qwen2.5-7B.

## Still Deferred

- Direct fMRI / BrainScore-like scores. If added, this should follow the APA
  and confound-control lessons from the reference papers rather than a plain
  encoding-score comparison.
- Full legacy task-accuracy evaluators for BLiMP, ARC logit-choice accuracy,
  GoEmotions classification, and ExploreToM generation. The clean pipeline uses
  loss-based evaluation as the canonical cross-domain metric; task-specific
  evaluators can be restored if they become necessary for a reviewer response.

## Excluded By Design

- Legacy orchestration scripts such as `run_everything.py`, `run_all.py`,
  `run_final.py`, and experiment-specific shell wrappers. These are replaced by
  the canonical CLI and `reproduce.sh`.
- Generated outputs, cached hidden states, paper figure images, and draft paper
  files.
- Signed-t localization as a main method. The paper argues for `|t|`; signed-t
  can be a small appendix diagnostic if needed.
- GoEmotions as the primary emotion localizer.
- ARC-Challenge as the primary reasoning analysis set.
- ExploreToM + SocialIQA as the primary ToM analysis set.
- Synthetic emotion-appraisal stimulus generation. The clean path uses released
  enVENT stimuli rather than treating dataset construction as a contribution.
- One-off sanity scripts whose checks should be folded into tests or
  robustness modules before being restored.

## Optional But Available

- Component-level analyses are intentionally exposed through
  `brainlike-eval components` rather than enabled in the default `reproduce.sh`
  path, because extracting all substrates is substantially slower and heavier
  than residual-stream hidden-state extraction.
- LEACE is available through `brainlike-eval directions` and the causal
  `directional` experiment. It should be treated as exploratory unless it
  produces stable gains over mean-difference directions.
