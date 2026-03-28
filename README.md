# D3: Brain-like Evaluation of LLM Functional Organization

LLM 的內部功能組織結構是否與人腦的功能分化原則相似？不需要人腦 fMRI 數據，用 Fedorenko et al. 的四網絡框架（Language / Multiple Demand / ToM / Emotion）作為 ground truth predictions，從 representation geometry 到 network topology 系統性地量化 LLM 的 brain-likeness。

## Design Choices

**Model**: 用 base model（不是 Instruct），避免 RLHF 引入的 representation 偏移。AlKhamissi et al. 2024 也是用 base model。

**Hidden states**: 取每層 transformer block output（residual stream, hidden_size 維），不是 MLP intermediate neurons。用 last-token pooling，跟 AlKhamissi et al. 一致。

**Neuron 定義**: residual stream 沒有 privileged basis，所以 Phase 2 同時用 mean activation difference 和 AUROC 兩個 selectivity 指標。兩者的 overlap 本身就是結果（mixed selectivity vs sparse control）。

**Co-activation correlation**: 跨所有 category 的樣本一起算 Pearson correlation，捕捉 signal correlation（shared tuning），不是 within-category noise correlation。對應 resting-state FC 的標準做法。

**SVD subspace**: 用右奇異向量（V）作為 feature space 的 basis，不是左奇異向量（U）。Principal angles 在 R^D 空間中計算。

**Graph construction**: 只保留正 correlation 的邊（負 correlation 歸零），Louvain 不接受負權重。這也符合 neuroscience FC 的慣例。

## What It Does

四個 phase，每個建立在前一個的輸出上：

**Phase 1 — Representation Geometry**: 確認不同 task 在 representation space 中有穩定可區分的幾何表示。算 intra-task compactness、centroid difference cosine、LDA concept vectors、centered SVD subspace principal angles、層間演變。結果對照 Fedorenko 的預測（Language ⊥ Reasoning, Language ~ ToM, etc.）。

**Phase 2 — Functional Localization**: 用 mean-diff 和 AUROC 兩個指標找 task-specific neurons。算雙指標 top-200 overlap（判斷 mixed selectivity vs sparse control）、cross-category overlap（判斷 Phase 3 是否可行）、permutation test 確認顯著性。

**Phase 3 — Functional Connectivity**: 以 Phase 2 選出的 neurons 為節點，跨所有樣本算 Pearson correlation，建 co-activation connectivity matrix。

**Phase 4 — Network Topology**: 對 connectivity matrix 做 threshold 建 sparse graph，算 modularity（Louvain）、small-world index、rich-club coefficient，整合成 brain-likeness composite score。

## Data

| Category | Dataset | Source |
|----------|---------|--------|
| Language | Fedorenko localizer sentences (240) | AlKhamissi repo, 10 CSV files |
| Reasoning | ARC-Challenge test | `allenai/ai2_arc` |
| Emotion | GoEmotions simplified → 6 Ekman + neutral | `google-research-datasets/go_emotions` |
| ToM | ExploreToM + Social IQa | `facebook/ExploreToM` + `allenai/social_i_qa` |

Language stimuli 需要手動下載：
```
git clone https://github.com/BKHMSI/llm-localization.git
cp llm-localization/stimuli/* data/stimuli/language/
```

## How to Run

```bash
pip install -r requirements.txt

# debug（LLaMA-3.2-1B, 50 samples, 快）
python scripts/run_all.py --debug --no-permutation

# 正式（改 config.yaml 裡的 model name 再跑）
python scripts/run_all.py

# 跳過 extraction（已有 cached hidden states）
python scripts/run_all.py --skip-extraction

# 只跑某個 phase
python scripts/run_all.py --phase 1 --skip-extraction
```

輸出存在 `outputs/{hidden_states,results,figures}/{model}_{n}/`，不同模型和樣本數的結果不會互相覆蓋。