# D3: Brain-like Evaluation of LLM Functional Organization

Does an LLM's internal functional organization resemble the human brain's four-network architecture? No fMRI data needed — uses Fedorenko et al.'s framework (Language / Multiple Demand / Theory of Mind / Emotion) as ground truth predictions.

## Pipeline

Three scales, mirroring how neuroscience establishes functional dissociation:

**Scale 1 — Dimension-Level Selectivity (Phase 2):** Contrast-based localization using paired stimuli (target + control per category). Welch's t-test per dimension, top k% = network mask. Measures IoU overlap and per-layer peaks.

**Scale 2 — Representation Geometry (Phase 1):** Pairwise linear CKA between task categories, evaluated against 6 brain predictions. Also: compactness, CKA layer evolution, restricted geometry (Phase 2 dims only), t-SNE.

**Scale 3 — Network Topology (Phase 3/4):** Co-activation correlation matrix → sparse graph → small-world index, modularity (Louvain), NMI with task labels.

## Quick Start

```bash
pip install -r requirements.txt

# Debug (50 samples, fast)
python scripts/run_final.py --debug

# Full mode
python scripts/run_final.py

# Random baseline
python scripts/run_final.py --random-init

# Supplementary analyses (LDA artifact, centroid diff, contrast centroid)
python scripts/run_final.py --supplementary

# Skip extraction (reuse cached hidden states)
python scripts/run_final.py --skip-extraction

# Top-k% sensitivity sweep
for k in 0.5 1.0 2.0 5.0 10.0; do
  python scripts/run_final.py --debug --skip-extraction --top-k $k
done
```

Change model by editing `configs/config.yaml` → `model.name`.

## Data

| Category | Localizer (target vs control) | Analysis |
|---|---|---|
| Language | Sentences vs nonword strings (AlKhamissi) | Same localizer sentences |
| Reasoning | Hard arithmetic vs easy arithmetic | ARC-Challenge |
| Emotion | Emotional vs neutral (GoEmotions) | GoEmotions (6 Ekman) |
| ToM | False-belief vs true-belief (BigToM) | ExploreToM + Social IQa |

Language stimuli: `git clone https://github.com/BKHMSI/llm-localization.git && cp llm-localization/stimuli/* data/stimuli/language/`