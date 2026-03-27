"""
Data loaders for 4 task categories.

Two types of data:
  - Localizer stimuli: paired target + control for contrast-based localization (Phase 2)
  - Analysis stimuli: original task data for geometry/connectivity analysis (Phase 1/3/4)
"""

import os
import csv
import glob
import json
import random
import numpy as np
from typing import List, Dict, Tuple

from datasets import load_dataset


EKMAN_CATEGORIES = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]

GOEMOTIONS_TO_EKMAN = {
    "anger": "anger", "annoyance": "anger", "disapproval": "anger",
    "disgust": "disgust",
    "fear": "fear", "nervousness": "fear",
    "joy": "joy", "amusement": "joy", "approval": "joy", "excitement": "joy",
    "gratitude": "joy", "love": "joy", "optimism": "joy", "relief": "joy",
    "pride": "joy", "admiration": "joy", "desire": "joy", "caring": "joy",
    "sadness": "sadness", "disappointment": "sadness", "embarrassment": "sadness",
    "grief": "sadness", "remorse": "sadness",
    "surprise": "surprise", "realization": "surprise", "confusion": "surprise",
    "curiosity": "surprise",
}


# ===================================================================
# Localizer loaders (paired target + control)
# ===================================================================

def load_language_localizer(
    stimuli_dir: str,
    prompt_template: str,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict]]:
    random.seed(seed)
    csv_files = sorted(glob.glob(os.path.join(stimuli_dir, "langloc_fmri_*.csv")))
    if not csv_files:
        raise FileNotFoundError(
            f"Language stimuli not found at {stimuli_dir}. "
            f"Download from https://github.com/bkhmsi/llm-localization"
        )

    target, control = [], []
    for csv_path in csv_files:
        with open(csv_path, "r") as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                condition = row[-1].strip()
                words = [w.strip().lower() for w in row[1:-1]]
                sent = " ".join(words)
                sample = {
                    "text": prompt_template.format(text=sent),
                    "category": "language",
                    "meta": {"source": "alkhamissi_localizer", "condition": condition, "raw_text": sent},
                }
                if condition == "S":
                    target.append(sample)
                elif condition == "N":
                    control.append(sample)

    return target, control


def load_reasoning_localizer(seed: int = 42) -> Tuple[List[Dict], List[Dict]]:
    target, control = [], []

    np.random.seed(seed)
    for _ in range(100):
        n1, n2 = np.random.randint(100, 200), np.random.randint(100, 200)
        op = np.random.choice(["+", "-"])
        ans = n1 + n2 if op == "+" else n1 - n2
        target.append({
            "text": f"Question: Solve {n1} {op} {n2}?\nAnswer: {ans}",
            "category": "reasoning",
            "meta": {"source": "md_localizer", "condition": "hard"},
        })

    np.random.seed(seed)
    for _ in range(100):
        n1, n2 = np.random.randint(1, 20), np.random.randint(1, 20)
        op = np.random.choice(["+", "-"])
        ans = n1 + n2 if op == "+" else n1 - n2
        control.append({
            "text": f"Question: Solve {n1} {op} {n2}?\nAnswer: {ans}",
            "category": "reasoning",
            "meta": {"source": "md_localizer", "condition": "easy"},
        })

    return target, control


def load_emotion_localizer(
    prompt_template: str,
    max_samples: int = 500,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict]]:
    random.seed(seed)
    ds = load_dataset("google-research-datasets/go_emotions", "simplified", split="train")
    label_names = ds.features["labels"].feature.names

    emotional_pool, neutral_pool = [], []
    for item in ds:
        text = item["text"]
        label_ids = item["labels"]
        if len(label_ids) != 1:
            continue
        label_name = label_names[label_ids[0]]

        if label_name == "neutral":
            neutral_pool.append({
                "text": prompt_template.format(text=text),
                "category": "emotion",
                "meta": {"source": "goemotions", "condition": "neutral", "raw_text": text},
            })
        else:
            ekman = GOEMOTIONS_TO_EKMAN.get(label_name)
            if ekman is None:
                continue
            emotional_pool.append({
                "text": prompt_template.format(text=text),
                "category": "emotion",
                "meta": {"source": "goemotions", "condition": "emotional", "ekman_label": ekman, "raw_text": text},
            })

    by_ekman = {}
    for s in emotional_pool:
        lbl = s["meta"]["ekman_label"]
        by_ekman.setdefault(lbl, []).append(s)

    per_cat = max_samples // len(EKMAN_CATEGORIES)
    remainder = max_samples - per_cat * len(EKMAN_CATEGORIES)
    target = []
    for idx, ekman in enumerate(EKMAN_CATEGORIES):
        pool = by_ekman.get(ekman, [])
        random.shuffle(pool)
        take = per_cat + (1 if idx < remainder else 0)
        target.extend(pool[:take])
    random.shuffle(target)
    target = target[:max_samples]

    random.shuffle(neutral_pool)
    control = neutral_pool[:len(target)]

    return target, control


def load_tom_localizer(
    bigtom_dir: str = "data/bigtom/conditions",
    max_samples: int = 600,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict]]:
    random.seed(seed)

    def read_bigtom_csv(path):
        samples = []
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(";")
                if len(parts) < 3:
                    continue
                story, question, answer = parts[0], parts[1], parts[2]
                text = f"{story}\nQuestion: {question}\nAnswer: {answer}"
                samples.append({
                    "text": text,
                    "category": "tom",
                    "meta": {"source": "bigtom", "question": question},
                })
        return samples

    fb_path = os.path.join(bigtom_dir, "0_forward_belief_false_belief", "stories.csv")
    tb_path = os.path.join(bigtom_dir, "0_forward_belief_true_belief", "stories.csv")

    if not os.path.exists(fb_path) or not os.path.exists(tb_path):
        raise FileNotFoundError(
            f"BigToM stimuli not found at {bigtom_dir}. "
            f"Clone https://github.com/cicl-stanford/procedural-evals-tom and run generate_conditions.py"
        )

    fb_pool = read_bigtom_csv(fb_path)
    tb_pool = read_bigtom_csv(tb_path)

    random.shuffle(fb_pool)
    random.shuffle(tb_pool)
    n = min(max_samples, len(fb_pool), len(tb_pool))
    return fb_pool[:n], tb_pool[:n]


def load_all_localizer_data(config: dict, debug: bool = False):
    n = config["data"]["debug_samples"] if debug else config["data"]["samples_per_category"]
    prompts = config["prompts"]
    seed = config["data"]["seed"]

    print("=" * 60)
    print(f"Loading LOCALIZER data ({'DEBUG' if debug else 'FULL'} mode)")
    print("=" * 60)

    data = {}

    print("\n[1/4] Language localizer (sentences vs nonwords)...")
    t, c = load_language_localizer(
        stimuli_dir=config["data"]["language"].get("alkhamissi_stimuli_path", "data/stimuli/language/"),
        prompt_template=prompts["language"], seed=seed,
    )
    print(f"  -> {len(t)} target, {len(c)} control")
    data["language"] = (t, c)

    print("\n[2/4] Reasoning localizer (hard vs easy arithmetic)...")
    t, c = load_reasoning_localizer(seed=seed)
    print(f"  -> {len(t)} target, {len(c)} control")
    data["reasoning"] = (t, c)

    print("\n[3/4] Emotion localizer (emotional vs neutral)...")
    t, c = load_emotion_localizer(prompt_template=prompts["emotion"], max_samples=n, seed=seed)
    print(f"  -> {len(t)} target, {len(c)} control")
    data["emotion"] = (t, c)

    print("\n[4/4] ToM localizer (false-belief vs true-belief)...")
    t, c = load_tom_localizer(
        bigtom_dir=config["data"].get("tom", {}).get("bigtom_dir", "data/bigtom/conditions"),
        max_samples=n if not debug else config["data"]["debug_samples"],
        seed=seed,
    )
    print(f"  -> {len(t)} target, {len(c)} control")
    data["tom"] = (t, c)

    return data


# ===================================================================
# Analysis loaders (original task stimuli for Phase 1/3/4)
# ===================================================================

def load_language_data(
    stimuli_dir: str,
    prompt_template: str,
    max_samples: int = 500,
    seed: int = 42,
) -> List[Dict]:
    random.seed(seed)
    samples = []

    csv_files = sorted(glob.glob(os.path.join(stimuli_dir, "langloc_fmri_*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"Language stimuli not found at {stimuli_dir}.")

    for csv_path in csv_files:
        with open(csv_path, "r") as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                condition = row[-1].strip()
                if condition != "S":
                    continue
                words = [w.strip() for w in row[1:-1]]
                sent = " ".join(words)
                samples.append({
                    "text": prompt_template.format(text=sent),
                    "category": "language",
                    "meta": {"source": "alkhamissi_localizer", "raw_text": sent},
                })

    if len(samples) > max_samples:
        random.shuffle(samples)
        samples = samples[:max_samples]

    return samples


def load_reasoning_data(
    prompt_template: str,
    max_samples: int = 1100,
    seed: int = 42,
) -> List[Dict]:
    random.seed(seed)
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")

    samples = []
    for item in ds:
        question = item["question"]
        choices = item["choices"]
        labels = choices["label"]
        texts = choices["text"]

        choice_map = {}
        for lbl, txt in zip(labels, texts):
            choice_map[lbl] = txt

        if len(choice_map) == 4 and all(k in choice_map for k in ["A", "B", "C", "D"]):
            formatted = prompt_template.format(
                question=question, A=choice_map["A"], B=choice_map["B"],
                C=choice_map["C"], D=choice_map["D"],
            )
            samples.append({
                "text": formatted,
                "category": "reasoning",
                "meta": {"source": "arc_challenge", "answer": item["answerKey"], "question": question},
            })

    if len(samples) > max_samples:
        random.shuffle(samples)
        samples = samples[:max_samples]

    return samples


EKMAN_CATEGORIES_WITH_NEUTRAL = ["anger", "disgust", "fear", "joy", "sadness", "surprise", "neutral"]

def load_emotion_data(
    prompt_template: str,
    max_samples: int = 1000,
    seed: int = 42,
) -> List[Dict]:
    random.seed(seed)
    ds = load_dataset("google-research-datasets/go_emotions", "simplified", split="train")
    label_names = ds.features["labels"].feature.names

    samples = []
    for item in ds:
        text = item["text"]
        label_ids = item["labels"]
        if len(label_ids) != 1:
            continue
        label_name = label_names[label_ids[0]]
        ekman = GOEMOTIONS_TO_EKMAN.get(label_name)
        if ekman is None:
            continue
        samples.append({
            "text": prompt_template.format(text=text),
            "category": "emotion",
            "meta": {"source": "goemotions", "ekman_label": ekman, "original_label": label_name, "raw_text": text},
        })

    by_ekman = {}
    for s in samples:
        lbl = s["meta"]["ekman_label"]
        by_ekman.setdefault(lbl, []).append(s)

    per_category = max_samples // len(EKMAN_CATEGORIES)
    remainder = max_samples - per_category * len(EKMAN_CATEGORIES)
    balanced = []
    for idx, ekman in enumerate(EKMAN_CATEGORIES):
        pool = by_ekman.get(ekman, [])
        random.shuffle(pool)
        take = per_category + (1 if idx < remainder else 0)
        balanced.extend(pool[:take])

    random.shuffle(balanced)
    return balanced[:max_samples]


def load_tom_data(
    tomi_template: str,
    social_iqa_template: str,
    max_samples: int = 500,
    seed: int = 42,
) -> List[Dict]:
    random.seed(seed)
    samples = []

    ds_etom = load_dataset("facebook/ExploreToM", split="train")
    etom_count = 0
    for item in ds_etom:
        story = item.get("infilled_story", "")
        question = item.get("question", "")
        if story and question:
            formatted = tomi_template.format(story=story, question=question)
            samples.append({
                "text": formatted,
                "category": "tom",
                "meta": {"source": "exploretom", "story": story[:500], "question": question, "answer": item.get("expected_answer", "")},
            })
            etom_count += 1
            if etom_count >= max_samples // 2:
                break
    print(f"  Loaded {etom_count} ExploreToM samples")

    ds_siqa = load_dataset("allenai/social_i_qa", split="validation", trust_remote_code=True)
    siqa_count = 0
    for item in ds_siqa:
        context = item.get("context", "")
        question = item.get("question", "")
        answerA = item.get("answerA", "")
        answerB = item.get("answerB", "")
        answerC = item.get("answerC", "")
        if context and question:
            formatted = social_iqa_template.format(
                context=context, question=question,
                answerA=answerA, answerB=answerB, answerC=answerC,
            )
            samples.append({
                "text": formatted,
                "category": "tom",
                "meta": {"source": "social_iqa", "context": context, "question": question, "answer": item.get("label", "")},
            })
            siqa_count += 1
            if siqa_count >= max_samples // 2:
                break
    print(f"  Loaded {siqa_count} Social IQa samples")

    random.shuffle(samples)
    return samples[:max_samples]


def load_all_analysis_data(config: dict, debug: bool = False) -> Dict[str, List[Dict]]:
    n = config["data"]["debug_samples"] if debug else config["data"]["samples_per_category"]
    prompts = config["prompts"]

    print("=" * 60)
    print(f"Loading ANALYSIS data ({'DEBUG' if debug else 'FULL'} mode, target={n}/category)")
    print("=" * 60)

    data = {}

    print("\n[1/4] Language...")
    data["language"] = load_language_data(
        stimuli_dir=config["data"]["language"].get("alkhamissi_stimuli_path", "data/stimuli/language/"),
        prompt_template=prompts["language"], max_samples=n, seed=config["data"]["seed"],
    )
    print(f"  -> {len(data['language'])} samples")

    print("\n[2/4] Reasoning...")
    data["reasoning"] = load_reasoning_data(
        prompt_template=prompts["reasoning"],
        max_samples=n if debug else 1100, seed=config["data"]["seed"],
    )
    print(f"  -> {len(data['reasoning'])} samples")

    print("\n[3/4] Emotion...")
    data["emotion"] = load_emotion_data(
        prompt_template=prompts["emotion"], max_samples=n, seed=config["data"]["seed"],
    )
    print(f"  -> {len(data['emotion'])} samples")

    print("\n[4/4] ToM / Social Cognition...")
    data["tom"] = load_tom_data(
        tomi_template=prompts["tom_tomi"],
        social_iqa_template=prompts["tom_social_iqa"],
        max_samples=n, seed=config["data"]["seed"],
    )
    print(f"  -> {len(data['tom'])} samples")

    total = sum(len(v) for v in data.values())
    print(f"\nTotal: {total} samples across {len(data)} categories")
    return data