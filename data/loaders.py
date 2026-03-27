"""
Data loaders for 4 task categories: Language, Reasoning, Emotion, ToM.
"""

import os
import json
import random
from typing import List, Dict
from datasets import load_dataset


EKMAN_CATEGORIES = ["anger", "disgust", "fear", "joy", "sadness", "surprise", "neutral"]

GOEMOTIONS_TO_EKMAN = {
    "anger": "anger",
    "annoyance": "anger",
    "disapproval": "anger",
    "disgust": "disgust",
    "fear": "fear",
    "nervousness": "fear",
    "joy": "joy",
    "amusement": "joy",
    "approval": "joy",
    "excitement": "joy",
    "gratitude": "joy",
    "love": "joy",
    "optimism": "joy",
    "relief": "joy",
    "pride": "joy",
    "admiration": "joy",
    "desire": "joy",
    "caring": "joy",
    "sadness": "sadness",
    "disappointment": "sadness",
    "embarrassment": "sadness",
    "grief": "sadness",
    "remorse": "sadness",
    "surprise": "surprise",
    "realization": "surprise",
    "confusion": "surprise",
    "curiosity": "surprise",
    "neutral": "neutral",
}


def load_language_data(
    stimuli_dir: str,
    prompt_template: str,
    max_samples: int = 500,
    seed: int = 42,
) -> List[Dict]:
    random.seed(seed)
    samples = []

    import csv
    import glob

    csv_files = sorted(glob.glob(os.path.join(stimuli_dir, "langloc_fmri_*.csv")))
    if not csv_files:
        raise FileNotFoundError(
            f"Language stimuli not found at {stimuli_dir}. "
            f"Download from https://github.com/bkhmsi/llm-localization "
            f"using: bash scripts/download_lang_stimuli.sh"
        )

    for csv_path in csv_files:
        with open(csv_path, "r") as f:
            reader = csv.reader(f)
            header = next(reader)
            for row in reader:
                condition = row[-1].strip()
                if condition != "S":
                    continue
                words = [w.strip() for w in row[1:-1]]
                sent = " ".join(words)
                samples.append({
                    "text": prompt_template.format(text=sent),
                    "category": "language",
                    "meta": {"source": "alkhamissi_localizer", "raw_text": sent, "file": os.path.basename(csv_path)},
                })

    if len(samples) > max_samples:
        random.shuffle(samples)
        samples = samples[:max_samples]

    return samples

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
                question=question,
                A=choice_map["A"],
                B=choice_map["B"],
                C=choice_map["C"],
                D=choice_map["D"],
            )
            samples.append({
                "text": formatted,
                "category": "reasoning",
                "meta": {
                    "source": "arc_challenge",
                    "answer": item["answerKey"],
                    "question": question,
                },
            })

    if len(samples) > max_samples:
        random.shuffle(samples)
        samples = samples[:max_samples]

    return samples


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
            "meta": {
                "source": "goemotions",
                "ekman_label": ekman,
                "original_label": label_name,
                "raw_text": text,
            },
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
                "meta": {
                    "source": "exploretom",
                    "story": story[:500],
                    "question": question,
                    "answer": item.get("expected_answer", ""),
                },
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
                context=context,
                question=question,
                answerA=answerA,
                answerB=answerB,
                answerC=answerC,
            )
            samples.append({
                "text": formatted,
                "category": "tom",
                "meta": {
                    "source": "social_iqa",
                    "context": context,
                    "question": question,
                    "answer": item.get("label", ""),
                },
            })
            siqa_count += 1
            if siqa_count >= max_samples // 2:
                break
    print(f"  Loaded {siqa_count} Social IQa samples")

    random.shuffle(samples)
    return samples[:max_samples]


def load_all_data(config: dict, debug: bool = False) -> Dict[str, List[Dict]]:
    n = config["data"]["debug_samples"] if debug else config["data"]["samples_per_category"]
    prompts = config["prompts"]

    print("=" * 60)
    print(f"Loading data ({'DEBUG' if debug else 'FULL'} mode, target={n}/category)")
    print("=" * 60)

    data = {}

    print("\n[1/4] Language...")
    data["language"] = load_language_data(
        stimuli_dir=config["data"]["language"].get("alkhamissi_stimuli_path", "data/stimuli/language/"),
        prompt_template=prompts["language"],
        max_samples=n,
        seed=config["data"]["seed"],
    )
    print(f"  -> {len(data['language'])} samples")

    print("\n[2/4] Reasoning...")
    data["reasoning"] = load_reasoning_data(
        prompt_template=prompts["reasoning"],
        max_samples=n if debug else 1100,
        seed=config["data"]["seed"],
    )
    print(f"  -> {len(data['reasoning'])} samples")

    print("\n[3/4] Emotion...")
    data["emotion"] = load_emotion_data(
        prompt_template=prompts["emotion"],
        max_samples=n,
        seed=config["data"]["seed"],
    )
    print(f"  -> {len(data['emotion'])} samples")

    print("\n[4/4] ToM / Social Cognition...")
    data["tom"] = load_tom_data(
        tomi_template=prompts["tom_tomi"],
        social_iqa_template=prompts["tom_social_iqa"],
        max_samples=n,
        seed=config["data"]["seed"],
    )
    print(f"  -> {len(data['tom'])} samples")

    total = sum(len(v) for v in data.values())
    print(f"\nTotal: {total} samples across {len(data)} categories")
    return data