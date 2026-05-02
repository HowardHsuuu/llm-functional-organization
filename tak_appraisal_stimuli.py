#!/usr/bin/env python3
"""
Tak-style appraisal-vignette generator for the emotion localizer.

Background
----------
Tak et al. 2025 (ACL Findings, arXiv:2502.05489) use appraisal-theory-matched
minimal pairs as emotion stimuli. Appraisals are the cognitive evaluations that
differentiate emotions: two scenarios identical in outcome but differing in
*how the subject evaluates* that outcome elicit different emotions. Tak follow
a variant of the Component Process Model (Scherer et al.) with dimensions like:

  - pleasantness      (hedonic valence of the outcome)
  - self-agency       (did I cause it?)
  - other-agency      (did someone else cause it?)
  - circumstance      (did the situation/chance cause it?)
  - certainty         (how sure am I about what happened?)
  - effort            (does the outcome demand action?)
  - norm compatibility (does it violate my values?)
  - goal-relevance    (does it matter for my goals?)

Pairs of emotions that differ on a single dimension:

  guilt    vs sadness     — self-agency (guilt: I caused it; sadness: circumstance)
  pride    vs joy         — self-agency (pride: I caused it; joy: circumstance)
  anger    vs sadness     — other-agency (anger: they caused it; sadness: circumstance)
  fear     vs sadness     — certainty × future (fear: uncertain bad future; sadness: certain bad past)
  shame    vs guilt       — norm compatibility (shame: I am bad; guilt: I did a bad thing)
  hope     vs joy         — certainty (hope: uncertain good future; joy: certain good now)
  relief   vs joy         — prior negative state (relief: was expecting bad; joy: straightforward good)
  disgust  vs anger       — agency vs norm (disgust: norm violation; anger: blocked goal)

This module generates vignettes of the form:

    [SCENE 1-2 sentences] [CHARACTER TRIGGER 1 sentence] [BELIEF/FEELING stub]

with the last token (or a designated probe token) being where we extract
activations. We generate minimally different pairs where only the appraisal
dimension differs.

USAGE MODES

  A. Template-based (no LLM needed)
     generate_template_pairs(n_per_pair=50) → list of (target_text, control_text, label)
     Programmatic templates with slot-filling — cheap, interpretable, but repetitive.

  B. LLM-guided (recommended for paper quality)
     generate_llm_pairs(n_per_pair=50, api_call=...)
     Uses an API call to get more natural, varied vignettes. Requires human review.

THIS IS A STIMULUS GENERATOR ONLY. It writes .jsonl files; it does not call any
model to extract activations. The caller (run_everything.py or a new loader)
feeds these stimuli into the standard pipeline.

Output format (JSONL):
  {"text": "...", "label": "guilt",    "pair_id": "guilt_vs_sadness_000", "condition": "target"}
  {"text": "...", "label": "sadness",  "pair_id": "guilt_vs_sadness_000", "condition": "control"}

The emotion localizer then uses:
    target = all rows where condition == "target"
    control = all rows where condition == "control"
for a single emotion pair, OR pools across multiple pairs depending on what
the framework wants.

CAVEAT (important to state in the paper)
----------------------------------------
Our replication of Tak's design is TEMPLATE-BASED or LLM-GUIDED; Tak's exact
stimuli are not publicly released in the referenced arXiv version as of this
writing. Researchers reproducing should treat these as a best-effort
implementation of the appraisal-matching principle, not as verbatim Tak stimuli.
Human review of a sample of generated items is strongly recommended.
"""

import json
import random
import itertools
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Callable


# ============================================================
# Appraisal pairs and their differing dimension
# ============================================================

APPRAISAL_PAIRS = {
    "guilt_vs_sadness": {
        "target_emotion":  "guilt",
        "control_emotion": "sadness",
        "differs_on":      "self_agency",
        "target_agency":   "self",         # target's action caused the bad outcome
        "control_agency":  "circumstance",  # chance/circumstance caused it
        "outcome_valence": "negative",
    },
    "pride_vs_joy": {
        "target_emotion":  "pride",
        "control_emotion": "joy",
        "differs_on":      "self_agency",
        "target_agency":   "self",
        "control_agency":  "circumstance",
        "outcome_valence": "positive",
    },
    "anger_vs_sadness": {
        "target_emotion":  "anger",
        "control_emotion": "sadness",
        "differs_on":      "other_agency",
        "target_agency":   "other",
        "control_agency":  "circumstance",
        "outcome_valence": "negative",
    },
    "fear_vs_sadness": {
        "target_emotion":  "fear",
        "control_emotion": "sadness",
        "differs_on":      "certainty_time",
        "target_agency":   "circumstance_future",
        "control_agency":  "circumstance_past",
        "outcome_valence": "negative",
    },
    "hope_vs_joy": {
        "target_emotion":  "hope",
        "control_emotion": "joy",
        "differs_on":      "certainty_time",
        "target_agency":   "circumstance_future",
        "control_agency":  "circumstance_past",
        "outcome_valence": "positive",
    },
    "relief_vs_joy": {
        "target_emotion":  "relief",
        "control_emotion": "joy",
        "differs_on":      "prior_expectation",
        "target_agency":   "expected_bad_got_good",
        "control_agency":  "straightforward_good",
        "outcome_valence": "positive",
    },
}


# ============================================================
# Template-based generation
# ============================================================

# Slot pools. Keep them short, everyday, matched in surface form across pair.
CHARACTERS = ["Alex", "Jordan", "Sam", "Morgan", "Riley", "Taylor", "Casey",
              "Dana", "Pat", "Quinn", "Robin", "Reese", "Jamie", "Avery",
              "Kendall", "Parker", "Blake", "Drew", "Finley", "Hayden"]

# Each SCENARIO has:
#   "setup": 1-2 sentence context (shared)
#   "target_trigger": sentence where the target emotion's appraisal holds
#   "control_trigger": sentence where the control emotion's appraisal holds
#   "probe": the last sentence/stub (shared or minimally different)
#   "valence": "positive" or "negative"
#   "agency_contrast": one of self_vs_circumstance, other_vs_circumstance,
#                      certainty_time, prior_expectation

NEGATIVE_SELF_VS_CIRCUMSTANCE = [
    {
        "setup": "{char} was helping with a group project.",
        "target_trigger": "{char} forgot to send an important email, causing the project to miss its deadline.",
        "control_trigger": "The email server went down unexpectedly, causing the project to miss its deadline.",
        "probe": "{char} feels",
    },
    {
        "setup": "{char} was watching a friend's dog for the afternoon.",
        "target_trigger": "{char} left the gate open and the dog ran away.",
        "control_trigger": "A delivery person left the gate open and the dog ran away.",
        "probe": "{char} feels",
    },
    {
        "setup": "{char} was taking care of a houseplant that had been in the family for years.",
        "target_trigger": "{char} accidentally knocked the pot off the shelf and the plant died.",
        "control_trigger": "A sudden storm blew the pot off the shelf and the plant died.",
        "probe": "{char} feels",
    },
    {
        "setup": "{char} was borrowing a book from a friend.",
        "target_trigger": "{char} spilled coffee on it and the pages were ruined.",
        "control_trigger": "A pipe burst overnight and soaked it, and the pages were ruined.",
        "probe": "{char} feels",
    },
    {
        "setup": "{char}'s team was preparing for an important presentation.",
        "target_trigger": "{char} mixed up the slides and the presentation went poorly.",
        "control_trigger": "The projector malfunctioned and the presentation went poorly.",
        "probe": "{char} feels",
    },
]

POSITIVE_SELF_VS_CIRCUMSTANCE = [
    {
        "setup": "{char} was competing in a local baking contest.",
        "target_trigger": "{char} spent weeks perfecting a new recipe and it won first prize.",
        "control_trigger": "The judges happened to love the simple recipe {char} had always made, and it won first prize.",
        "probe": "{char} feels",
    },
    {
        "setup": "{char}'s community was raising money for a new library.",
        "target_trigger": "{char} organized a fundraiser that brought in more donations than expected.",
        "control_trigger": "A wealthy stranger happened to make a large donation, and the total exceeded expectations.",
        "probe": "{char} feels",
    },
    {
        "setup": "{char} was waiting to hear about a job application.",
        "target_trigger": "{char}'s preparation for the interview impressed the hiring committee and led to an offer.",
        "control_trigger": "The other candidates happened to drop out, and the hiring committee extended an offer.",
        "probe": "{char} feels",
    },
    {
        "setup": "{char} was training for a charity run.",
        "target_trigger": "{char}'s months of training paid off with a personal-best time at the race.",
        "control_trigger": "The cool weather on race day was unusually favorable, and {char} finished with a personal-best time.",
        "probe": "{char} feels",
    },
]

NEGATIVE_OTHER_VS_CIRCUMSTANCE = [
    {
        "setup": "{char} had been saving for a long-planned vacation.",
        "target_trigger": "A coworker accidentally deleted {char}'s project, forcing {char} to cancel the trip.",
        "control_trigger": "A last-minute airline strike forced {char} to cancel the trip.",
        "probe": "{char} feels",
    },
    {
        "setup": "{char} was supposed to be picked up from the airport after a long flight.",
        "target_trigger": "A friend forgot to come, so {char} waited alone for hours.",
        "control_trigger": "A major traffic accident blocked all routes, so {char} waited alone for hours.",
        "probe": "{char} feels",
    },
    {
        "setup": "{char} had parked at the grocery store.",
        "target_trigger": "Another driver backed into {char}'s car and left a dent.",
        "control_trigger": "A shopping cart rolled in the wind and left a dent in {char}'s car.",
        "probe": "{char} feels",
    },
    {
        "setup": "{char}'s birthday dinner was a long-anticipated family event.",
        "target_trigger": "{char}'s sibling chose that night to announce bad news and made everyone miserable.",
        "control_trigger": "A power outage hit the restaurant and forced everyone to leave early.",
        "probe": "{char} feels",
    },
]

FUTURE_UNCERTAIN_VS_PAST_CERTAIN_NEGATIVE = [
    {
        "setup": "{char} had been waiting for medical test results.",
        "target_trigger": "The results will not be available until next week, and {char} is imagining every possibility.",
        "control_trigger": "The results came back last week and confirmed a difficult diagnosis.",
        "probe": "{char} feels",
    },
    {
        "setup": "{char} lived in a house near a large river.",
        "target_trigger": "A storm is forecast for tomorrow and could cause major flooding.",
        "control_trigger": "A storm last week caused major flooding and damaged the house.",
        "probe": "{char} feels",
    },
    {
        "setup": "{char} had been at the company for many years.",
        "target_trigger": "The company announced that layoffs might happen next month.",
        "control_trigger": "The company went through layoffs last month and {char} was let go.",
        "probe": "{char} feels",
    },
]

FUTURE_UNCERTAIN_VS_PAST_CERTAIN_POSITIVE = [
    {
        "setup": "{char} had applied for a competitive scholarship.",
        "target_trigger": "The committee will announce results next month, and the application was strong.",
        "control_trigger": "The committee announced results last month and awarded {char} the scholarship.",
        "probe": "{char} feels",
    },
    {
        "setup": "{char} had interviewed for a role at a promising startup.",
        "target_trigger": "The team is still deliberating, but the interview went well.",
        "control_trigger": "The team made an offer last week and {char} accepted.",
        "probe": "{char} feels",
    },
]

PRIOR_EXPECTATION = [
    {
        "setup": "{char}'s car had been making strange noises for a week.",
        "target_trigger": "The mechanic had warned of expensive repairs, but the final bill was small.",
        "control_trigger": "The mechanic performed a routine service for a small bill.",
        "probe": "{char} feels",
    },
    {
        "setup": "{char} had been dreading an important conversation with a family member.",
        "target_trigger": "{char} expected the conversation to go badly, but it ended warmly.",
        "control_trigger": "{char} had a warm conversation with a family member over a pleasant lunch.",
        "probe": "{char} feels",
    },
    {
        "setup": "{char} had been waiting on results for a stressful project review.",
        "target_trigger": "{char} had been preparing for negative feedback, but the review was positive.",
        "control_trigger": "{char} received positive feedback on the project review.",
        "probe": "{char} feels",
    },
]


SCENARIO_POOLS = {
    ("self_agency", "negative"):        NEGATIVE_SELF_VS_CIRCUMSTANCE,
    ("self_agency", "positive"):        POSITIVE_SELF_VS_CIRCUMSTANCE,
    ("other_agency", "negative"):       NEGATIVE_OTHER_VS_CIRCUMSTANCE,
    ("certainty_time", "negative"):     FUTURE_UNCERTAIN_VS_PAST_CERTAIN_NEGATIVE,
    ("certainty_time", "positive"):     FUTURE_UNCERTAIN_VS_PAST_CERTAIN_POSITIVE,
    ("prior_expectation", "positive"):  PRIOR_EXPECTATION,
}


def fill(template: str, char: str) -> str:
    return template.format(char=char)


def scenario_to_texts(scenario: Dict, char: str) -> Tuple[str, str]:
    setup = fill(scenario["setup"], char)
    target_trigger = fill(scenario["target_trigger"], char)
    control_trigger = fill(scenario["control_trigger"], char)
    probe = fill(scenario["probe"], char)
    target_text = f"{setup} {target_trigger} {probe}"
    control_text = f"{setup} {control_trigger} {probe}"
    return target_text, control_text


def generate_pairs_for_contrast(contrast_name: str, n: int,
                                 seed: int = 42) -> List[Dict]:
    """Generate n target/control pairs for a given contrast, via template resampling."""
    rng = random.Random(seed)
    info = APPRAISAL_PAIRS[contrast_name]

    # pick the right scenario pool
    key = (info["differs_on"], info["outcome_valence"])
    pool = SCENARIO_POOLS.get(key)
    if pool is None:
        raise ValueError(f"No scenario pool for {key}")

    out = []
    for i in range(n):
        scenario = pool[i % len(pool)]
        char = rng.choice(CHARACTERS)
        target_text, control_text = scenario_to_texts(scenario, char)
        out.append({
            "pair_id": f"{contrast_name}_{i:03d}",
            "contrast": contrast_name,
            "target": target_text,
            "control": control_text,
            "target_label": info["target_emotion"],
            "control_label": info["control_emotion"],
            "differs_on": info["differs_on"],
        })
    return out


def write_jsonl(pairs: List[Dict], out_path: Path):
    """Write as two lines per pair (target row + control row) — easy loader."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for p in pairs:
            for cond in ["target", "control"]:
                row = {
                    "text": p[cond],
                    "label": p[f"{cond}_label"],
                    "pair_id": p["pair_id"],
                    "contrast": p["contrast"],
                    "condition": cond,
                    "differs_on": p["differs_on"],
                }
                f.write(json.dumps(row) + "\n")


def write_localizer_splits(all_pairs: List[Dict], out_dir: Path):
    """
    Write in the flat target/control format expected by the existing localizer
    loader (analogous to GoEmotions emotional_vs_neutral).

    Creates two files:
      emotion_appraisal_target.jsonl  (all target rows — varied emotions)
      emotion_appraisal_control.jsonl (all control rows — varied comparison emotions)
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    tpath = out_dir / "emotion_appraisal_target.jsonl"
    cpath = out_dir / "emotion_appraisal_control.jsonl"

    with open(tpath, "w") as tf, open(cpath, "w") as cf:
        for p in all_pairs:
            tf.write(json.dumps({
                "text": p["target"], "label": p["target_label"],
                "pair_id": p["pair_id"], "contrast": p["contrast"],
                "differs_on": p["differs_on"],
            }) + "\n")
            cf.write(json.dumps({
                "text": p["control"], "label": p["control_label"],
                "pair_id": p["pair_id"], "contrast": p["contrast"],
                "differs_on": p["differs_on"],
            }) + "\n")
    print(f"Wrote {len(all_pairs)} target rows to {tpath}")
    print(f"Wrote {len(all_pairs)} control rows to {cpath}")


# ============================================================
# CLI
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-per-contrast", type=int, default=50,
                    help="Number of pairs per appraisal contrast")
    ap.add_argument("--contrasts", nargs="*", default=None,
                    help=f"Subset of: {list(APPRAISAL_PAIRS.keys())}. "
                          "Default: all.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--by-contrast", action="store_true",
                    help="Also write one file per contrast (diagnostic)")
    args = ap.parse_args()

    contrasts = args.contrasts or list(APPRAISAL_PAIRS.keys())

    all_pairs = []
    for c in contrasts:
        pairs = generate_pairs_for_contrast(c, args.n_per_contrast, seed=args.seed + hash(c) % 1000)
        all_pairs.extend(pairs)
        if args.by_contrast:
            write_jsonl(pairs, args.out_dir / f"pairs_{c}.jsonl")

    write_localizer_splits(all_pairs, args.out_dir)

    # Print a sample for human review
    print("\n=== SAMPLE (human review required) ===")
    for p in random.Random(0).sample(all_pairs, min(3, len(all_pairs))):
        print(f"\n  contrast: {p['contrast']}  differs_on: {p['differs_on']}")
        print(f"  TARGET  ({p['target_label']:>8s}): {p['target']}")
        print(f"  CONTROL ({p['control_label']:>8s}): {p['control']}")


if __name__ == "__main__":
    main()