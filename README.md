# D3: Brain-like Evaluation of LLM Functional Organization

## Design Choices

- **Base model only** (not Instruct) to avoid RLHF-induced representation shifts. Consistent with AlKhamissi et al. 2024.
- **Residual stream dimensions** as units (transformer block output, hidden_size), not MLP intermediate neurons. Last-token pooling.
- **Dual selectivity metrics** in Phase 2: mean activation difference + AUROC. The residual stream has no privileged basis, so both metrics are needed. Their overlap is itself a result (mixed selectivity vs sparse control).
- **Cross-category correlation** for co-activation: Pearson correlation computed across all categories concatenated, capturing signal correlation (shared tuning). Standard in resting-state FC.
- **Right singular vectors (V)** for SVD subspace analysis. Principal angles computed in R^D feature space.
- **Positive edges only** in graph construction. Negative correlations zeroed out before thresholding. Louvain requires non-negative weights; this also matches neuroscience FC convention.

## What It Does

Four phases, each building on the previous:

**Phase 1 — Representation Geometry.** Intra-task compactness, centroid difference cosine, LDA concept vectors, centered SVD subspace principal angles, layer-wise evolution. Results compared against Fedorenko's predictions (Language ⊥ Reasoning, Language ~ ToM, etc.).

**Phase 2 — Functional Localization.** Task-specific neuron selection via mean-diff and AUROC. Dual-metric top-200 overlap, cross-category overlap, permutation tests.

**Phase 3 — Functional Connectivity.** Co-activation correlation matrix from Phase 2 neurons across all samples.

**Phase 4 — Network Topology.** Sparse graph from thresholded connectivity matrix. Modularity (Louvain), small-world index, rich-club coefficient, brain-likeness composite score.

## Data

| Category | Dataset | Source |
|----------|---------|--------|
| Language | Fedorenko localizer sentences (240) | AlKhamissi repo, 10 CSV files |
| Reasoning | ARC-Challenge test | `allenai/ai2_arc` |
| Emotion | GoEmotions simplified, 6 Ekman + neutral | `google-research-datasets/go_emotions` |
| ToM | ExploreToM + Social IQa | `facebook/ExploreToM` + `allenai/social_i_qa` |

Language stimuli must be downloaded manually:

```bash
git clone https://github.com/BKHMSI/llm-localization.git
cp llm-localization/stimuli/* data/stimuli/language/
```

## How to Run

```bash
pip install -r requirements.txt

# Debug (LLaMA-3.2-1B, 50 samples/category)
python scripts/run_all.py --debug --no-permutation

# Full run (edit config.yaml to set model name first)
python scripts/run_all.py

# Skip extraction (reuse cached hidden states)
python scripts/run_all.py --skip-extraction

# Single phase
python scripts/run_all.py --phase 1 --skip-extraction
```

Outputs go to `outputs/{hidden_states,results,figures}/{model}_{n}/`. Different models and sample sizes never overwrite each other.