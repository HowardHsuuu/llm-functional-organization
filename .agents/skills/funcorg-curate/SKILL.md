---
name: funcorg-curate
description: "Prepare data for FuncOrg network studies. Match sources to localization, adaptive k selection, behavioral testing and optional analysis. Preserve purpose-specific datasets, split shared corpora where needed and check for leakage."
---

# Prepare FuncOrg study data

## Plan by experimental role

For each network, identify the intended contrast, behavior, intervention,
score and fixed or adaptive k. Inspect the available datasets, documentation,
official partitions, annotations and source IDs. Keep original data intact.
Map each required role to a source and partition **before** choosing a file
format. Record missing inputs and suggest what to collect for those roles.

| Role | When to include it | Inputs |
| --- | --- | --- |
| Localization | Every network | Target and control texts, or matched prompt pairs for attribution |
| Development | Adaptive k | Independent behavioral items for selecting k on each task |
| Final test | On-task effects, task selectivity or generalization to new items | Fresh behavioral items per task, reused across edits |
| Analysis | Optional RSA or CKA | Texts per network, aligned across networks for CKA |
| Reference | Optional shared calibration for mean replacement | A common list of texts |

Overlap needs no analysis corpus. Attribution localization still needs a
fresh test for on-task claims. For cross-task transfer alone among
attribution tasks, the user can reuse eligible target pairs with
`validate(tests="localizer_pairs", include_self=False)`. This omits self
effects and task selectivity. Adaptive k still needs development items.

## Choose catalog sources

Read [Choose your materials](../../../README.md#choose-your-materials).
Use `funcorg-data --list --domain language` or `fo.catalog(domain)` to
inspect formats, then check [source versions](../../../src/funcorg/sources.json),
usage terms and official partitions. Fetch only the requested names with
`fo.download_corpora(*names)`. Verify cached files with `funcorg-data --verify`
and the selected IDs. Keep stimuli and the cache out of distributions.

Use `fo.prepare_network(name, ...)` for one network at a time. Each role
accepts a dataset name or a list. A contrast provides texts, a choice
provides behavioral items, and a pair supports attribution and testing.

- **Dedicated sets** use `localizer="langloc", test="blimp"`. Add
  `development` or `analysis` sources if the study requires them. Analysis
  uses the clean prompt of a pair, the question of a choice or contrast texts.
- **Pool first** with `pool=["blimp_adjunct_island", "blimp_wh_island"]`.
  Inspect `fo.catalog_records(*names)`. Pass a `curate(rows)` function to
  filter, balance, reformat or assign shared group IDs before splitting.
  Keep `id` and `source` unchanged and use opaque group IDs. Each record must
  support all roles it could receive. Pooling holds out 20% of groups for
  testing by default. Set `dev_fraction` to reserve development groups.
  Before splitting, FuncOrg drops all copies of stimuli shared by different
  pool sources. Check `manifest["excluded_shared_ids"]` for exclusions.
- **Keep a dedicated localizer** with `localizer="arithmetic",
  pool=["prontoqa", "arc_challenge"], dev_fraction=0.2`. Only the pool is
  split. All remaining groups go to testing. For official test sets, keep
  them intact unless the study explicitly calls for repartitioning.

Pass the prepared corpus directly to `fo.localize(networks=...)`.
In `prepare_network`, `limit` caps each role after splitting. Reserve
independent geometry items with `analysis_fraction` or `analysis`.
Review `part.manifest` for sources, usable counts and assignments. Record
the curation procedure separately. The loader checks repeated groups and
stimuli within one network. Check paraphrases, templates and overlap
across networks yourself. For independent paired networks,
`fo.load_modularity_tasks(*names)` excludes shared prompts before splitting.
Its `limit` samples each task before splitting. All built-in networks use
catalog domain names. The paired source code is in `manifest["domain_code"]`.

### Source conventions

- Presets reserve 20% of behavioral groups for testing, 10% for analysis
  and 10% for development by default. Remaining pairs support attribution.
  Check `fo.preset(name).provenance` for exclusions. The arithmetic generator
  includes worked answers and repeated equations. Inspect the effects of
  operand size and token length.
- `langloc`, `tomloc` and `pain` provide separate text conditions. Contrast
  rows may contain only one side. `blimp` uses two agreement paradigms
  with prefix completions. Individual `blimp_*` sources provide grammatical
  versus ungrammatical texts and two-option judgments with shuffled order.
- `bigtom` offers completed false versus true belief stories or paired
  awareness prompts. Set `method="attribution"` for the latter. `tomi`
  selects mental-state questions. `exploretom` uses first-order Facebook
  stories flagged for false belief and up to four answer options.
- `math_difficulty` matches levels 5 and 1 within subject. Remove those
  questions from `math` before using it for tests. `prontoqa` uses facts
  and a true/false question. `arc_challenge` preserves answer order.
  These two and `exploretom` require the `parquet` extra.
- `envent_validation` reserves rated events. `envent` excludes these
  events. Both use masked text, omit conflicting labels and score the
  author's emotion label. The contrast changes the instruction from
  emotion inference to first-word retrieval. Keep respondent data private.
  The low-level `fo.materials.envent()` includes all events.
- Treat difficulty and instruction contrasts as exploratory. Use
  `fo.materials` for the original conditions or build custom records when
  these formats do not match the intended behavior.

## Prepare custom records

- **Dedicated sets.** Keep existing data in their native formats. For
  example, use sentences and nonwords to localize language units and a
  separate agreement benchmark to test them. Preserve official partitions.
  Load each source independently into `fo.NetworkSpec(name, target=targets,
  control=controls, test=tests)` or use `method="attribution", pairs=pairs`
  for localization. No row correspondence between these sets is required.
- **Shared corpus.** Split only if each candidate record supports every
  role it could receive. For `fo.prepare_corpus`, supply UTF-8 JSONL or
  dictionaries with a unique string `id` and a shared `group` for related
  variants. Group defaults to the ID. Use opaque IDs and group names
  because reports include split assignments. Auto-splitting text contrasts requires
  `target`, `control` and `test` on every row. Matched attribution pairs
  can serve either purpose. Set `dev_fraction` for adaptive k or
  `test_fraction=0` for transfer alone. To preserve assignments, label
  every row with `split` (`localizer`, `development`, `test`, `analysis`)
  and omit fractions. For dedicated analysis rows, supply `analysis` text
  alongside `id` and `split`.
- **Mixed sources.** Combine the approaches within or across networks.
  For example, keep the localizer intact and split only an unpartitioned
  behavioral benchmark into development and test sets by problem family.
  Pass the resulting items directly to the study.

For JSONL use one object per line. These examples show the two record
formats for separate files. Replace the placeholder values with actual
stimuli and check the answer direction.

```json
{"id":"a1","group":"family-a","clean":"clean prompt","corrupted":"changed prompt","answer":" answer","foil":" alternative"}
```

```json
{"id":"b1","group":"family-b","target":"target text","control":"control text","test":{"prompt":"test prompt","correct":" answer","incorrect":" alternative"}}
```

For a text contrast, `test` can also be a string or a paired object with
the four prompt and answer fields above. With explicit splits a localizer
row only needs its contrast, and a development or test row only its test.
When splitting automatically, the defaults hold out 20% of groups for
testing and none for development. Each holdout size rounds up. Confirm
that enough groups remain for localization before fitting the model.

## Choose network sizes

Decide before inspecting test results. Fixed k compares networks at equal
size. Adaptive k estimates the scale required for a prespecified effect
on each network's own task. Pick a comparable metric or give separate
thresholds by network. Both the raw effect and the effect after subtracting
the matched random mean must meet the threshold. Keep cross-task effects
for independent evaluation.

Localize at the largest candidate. Use `study.at_k(k)` for a fixed size or
`study.select_k(candidates=..., min_effect=...)` for adaptive sizes. By default
it uses the supplied networks' development items. An explicit mapping can
override them. Save the curves, intervention, threshold, seeds and actual
`study.sizes`. Report any `fo.NoEligibleSize` failure with missing networks.
Keep the final tests separate even if selection fails.

Validation inherits the selected intervention and scoring options, with
a fresh control seed. A shared reference can calibrate mean replacement
on both splits but must stay out of test items.

## Check compatibility and independence

1. Keep analysis texts independent of localization and size selection.
   Align CKA rows by a meaningful shared item ID before passing texts.
   Use strings for held-out likelihood, `fo.Choice` for choices or
   `fo.PromptPair` for paired tests. Patching and restoration require
   paired tests for every evaluated task. By default they edit the last
   prompt token. Use `position="all"` only for aligned prompts.
   Keep one test format per task. For task selectivity use comparable
   scores across tasks.
   For pairs check `clean`, `corrupted`, `answer` and usually `foil`.
   Verify that the preferred answer flips or document the intentional
   shared continuation. Preserve leading spaces in completions.
   A shared continuation uses conditional scores and bidirectional patching.
   Require a foil for restoration, normalized margin or both-correct scoring.
   Use patch for a bidirectional both-correct intervention.
2. Never invent labels or match unrelated rows by index. Flag missing
   annotations, prepare supported roles and label authorized synthetic
   items. Check answer validity, label balance, formatting, length,
   vocabulary cues and other confounds.
3. Track source IDs across **all** files and networks. Keep prompt pairs,
   variants of a story or problem, and templates being held out together.
   Check for duplicates, paraphrases and family overlap between selection
   and evaluation. A shared random seed cannot coordinate different files.
4. For separate sources, verify conversions, group membership and counts
   against the original partitions. For the shared loader, run
   `fo.prepare_corpus(name, source, ...)` and inspect `result.network`,
   `result.development` and `result.manifest["assignments"]`. It checks
   structure and exact prompt overlap within that input. With the intended
   tokenizer, check token collisions and alignment for all-position patching
   when available. Flag any pending tokenizer checks.

## Deliver

Return a per-network table of role, source, partition, item and group counts.
Include paths, field conversions, any split parameters and manifests,
exclusions, unresolved assumptions and checks actually run. Provide a minimal
loading example. Corpus preparation alone needs no model run.
