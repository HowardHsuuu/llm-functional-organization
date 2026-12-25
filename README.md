# FuncOrg

FuncOrg is a Python package for studying **functional organization in large
language models**. Localize a network of units for each function of interest,
test its causal role in behavior, and compare networks within the same model.

![Two contrasts identify blue and gold networks. Crosses mark separate interventions on each network. Both networks include the same central unit.](assets/overview.svg)

## Why functional organization?

FuncOrg grew out of an interest in how language models resemble the
human brain. In encoding studies, researchers fit a mapping from model
activations to human neural responses elicited by the same stimuli.
Accurate predictions on new stimuli can partly reflect shared sensitivity
to word identity or position. They leave open how each system organizes
the computations that support behavior.

**Functional organization** offers a complementary perspective. For
example, findings about the human language and multiple-demand networks
motivate a testable hypothesis about a model. Its language and reasoning
tasks may recruit distinct sets of units yet depend on some of the same
computations. FuncOrg lets you examine both unit overlap and the effects
of disrupting each network.

## How it works

### 1. Localize candidate networks

A network is a set of *k* units ranked across layers in one model.
Choose MLP neurons (`site="mlp"`) or coordinates at each block’s
output (`site="residual"`, the default).

- **Response to a contrast.** Supply target and control texts. By default,
  `abs_t` ranks units by the Welch *t* statistic on activation magnitudes.
  Use `signed_t` for signed responses. See [contrasts.py](examples/contrasts.py)
  to vary the controls or rank by differences in means.
- **Contribution to a prediction.** With paired prompts, `method="attribution"`
  estimates how much restoring each unit’s clean activation would improve
  the answer score on the corrupted prompt. This first-order approximation
  gives a ranking to test on new items.

**How large should the network be?**

- **Fixed k** holds the number of units constant for comparing overlap
  and effects. The same *k* may capture most of one network’s effect
  and only a fraction of another’s.
- **Adaptive k** asks how many top-ranked units it takes to produce a
  prespecified effect. On each network’s own development task, FuncOrg
  selects the smallest tested *k* that meets the threshold both before
  and after subtracting the mean effect of matched random interventions.

Choosing *k* on the network’s own task leaves cross-task effects for
independent testing. The selected size depends on the ranking,
intervention, task and threshold. A larger *k* alone cannot establish
that a function is more distributed.

### 2. Validate causal relevance

Intervene on one network at a time. Each row of the effect matrix
represents an edited network, each column a held-out task. The diagonal
gives each network’s effect on its own task.

- **Disrupt** with `mean` or `zero` to replace selected activations with
  their localizer means or zeros. With paired prompts, `patch` copies
  corrupted activations into the clean run. Positive effects indicate a
  score drop.
- **Restore or steer** to test whether the score improves. `restore`
  copies clean activations into the corrupted run. `steer` adds a
  scaled target–control or clean–corrupted difference. Positive effects
  indicate a score increase.

Check the model’s ability on each task first. A small drop near chance
is hard to interpret. For answer choices, compare `baseline_accuracy`
with `chance` in `result.effects` on clean prompts.

### 3. Compare functional organization

Two networks can share few units yet both contribute to the same task.
FuncOrg compares every pair of networks so you can examine how unit
overlap relates to behavioral specialization.

| Property | Research question | Measures |
| --- | --- | --- |
| **Size and depth** | How large is each network, and where are its units concentrated? | Unit count, mean and peak layer, layer entropy |
| **Unit overlap** | How much of each network belongs to the other? | Jaccard, Dice, fraction shared by each network, expected overlap under layer-matched random selection |
| **Task selectivity** | Does intervening on each network affect its own task more than the other task? | Each network’s effect on its own task minus its effect on the other task, and the sum of these differences (interaction contrast) |
| **Representational geometry** | Do activation patterns cluster by stimulus group? Are the same pairs of items similar across two matched sets? | Representational similarity analysis (RSA) on independent stimuli and linear centered kernel alignment (CKA) on matched items |

With **domain labels**, `result.compare(permutations=999)` tests whether
tasks in the same domain share more units or show stronger cross-task
effects. You need both within- and across-domain pairs. The optional
`stats` extra provides `funcorg.statistics.cluster_overlap` to compare
overlap-based clusters with domain labels using the adjusted Rand index.

## Quickstart

From the repository root with Python 3.10 or newer, run the demo on a
tiny, randomly initialized GPT-2. It checks the workflow and writes
`outputs/quickstart.json`.

```sh
python -m pip install .
funcorg-data language multiple_demand
python examples/quickstart.py
```

Supply a pretrained Hugging Face causal LM and its tokenizer. Start
with eight items per condition. For full datasets, pass the preset
names directly in `networks`.

```python
import funcorg as fo

names = ["language", "multiple_demand"]
networks = [fo.preset(name, limit=8) for name in names]
study = fo.localize(model, tokenizer, networks=networks, site="mlp", top_k=8)
result = study.validate(intervention="mean", metric="margin", n_random=5)
print(result.matrix(adjusted=True))

report = result.compare(task_selectivity=True)
for pair in report["pairs"]:
    print(pair["a"], pair["b"], pair["jaccard"])
    print(pair["task_selectivity"]["adjusted"])
result.save("outputs/study.json", task_selectivity=True)
```

Here the margin is the log probability of the correct answer minus that
of the best distractor. `adjusted=True` subtracts the average effect of
five random sets matched for unit count in each layer. Compare task
preferences only when the scores have comparable scales.

Three networks give nine effects and three pairs. Use `study.overlap()`
for unit comparisons alone. For RSA, use `result.compare(analysis=True)`
with reserved texts. Add `aligned=True` for CKA only when corresponding
rows across sets represent matched items. Equal counts alone are insufficient.

### Reuse the rankings at different sizes

Localize once at the largest candidate *k*. Use `study.at_k(4)` for four
units per network. For adaptive sizes, choose a threshold before validation
and run the following in place of the fixed-size validation above.

```python
try:
    adaptive = study.select_k(candidates=[2, 4, 8], min_effect=0.1, metric="margin")
except fo.NoEligibleSize as error:
    print(error.missing, error.curves)
else:
    print(adaptive.sizes)
    result = adaptive.validate()
    print(result.matrix(adjusted=True))
```

## Choose your materials

Each preset includes a text contrast, prompt pairs for attribution,
development and test items, and separate analysis texts. Download
additional presets by name with `funcorg-data`.

| Preset | Localization contrast | Held-out task |
| --- | --- | --- |
| `language` | [LangLoc](https://aclanthology.org/2025.naacl-long.544/) sentences vs. nonwords | Subject–verb agreement |
| `multiple_demand` | [Hard vs. easy arithmetic](https://arxiv.org/abs/2508.08276) | Symbolic addition and subtraction |
| `theory_of_mind` | [False beliefs vs. false photographs](https://arxiv.org/abs/2508.08276) | [BigToM](https://github.com/cicl-stanford/procedural-evals-tom) forward belief |

### Choose datasets from the catalog

Browse `fo.catalog("language")` or run `funcorg-data --list`. A **contrast**
provides localization texts, a **choice** provides a test, and a **pair**
can serve either role.

```python
a, b = "blimp_adjunct_island", "blimp_wh_island"
fo.download_corpora(a, b)

# Keep purpose-specific sets separate.
separate = fo.prepare_network("syntax", localizer=a, test=b)

# Or split a shared pool by group.
pooled = fo.prepare_network("syntax", pool=[a, b], dev_fraction=0.1, seed=42)
networks = [pooled, "multiple_demand"]
```

Inspect `pooled.manifest` for assignments and exclusions. You can also
keep a dedicated `localizer` and split only the behavioral `pool`.

### Use your own data

For separate sets, supply two lists of texts and held-out trials.
Each trial below contains a prompt, a correct completion and a distractor.

```python
custom = fo.NetworkSpec(
    "my_network",
    target=target_texts,
    control=control_texts,
    test=[fo.Choice(prompt, right, wrong) for prompt, right, wrong in trials],
)
networks = [custom, "language"]
```

For patching or restoration, supply `fo.PromptPair(clean, corrupted, answer, foil)`
tests for every network. These interventions edit the last prompt token
by default. See [patching.py](examples/patching.py).

For a single corpus, pass `fo.prepare_corpus("my_network", "items.jsonl")`
directly in `networks`. Give related records the same `group` to keep
them together. Reserve development items with `dev_fraction` and
analysis texts with `analysis_fraction`. The
[`$funcorg-curate` skill](.agents/skills/funcorg-curate/SKILL.md)
covers record formats, source selection and leakage checks.

Run `python -m pip install '.[parquet]'` for ARC-Challenge, ProntoQA and ExploreToM.
FuncOrg uses the MIT license. Downloaded datasets retain their own terms.
