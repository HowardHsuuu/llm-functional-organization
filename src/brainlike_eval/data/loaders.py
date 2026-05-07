from __future__ import annotations

import ast
import csv
import glob
import random
from collections.abc import Iterable as IterableABC
from pathlib import Path
from typing import Iterable

import numpy as np

from brainlike_eval.data.schemas import Sample


CATEGORIES = ["language", "reasoning", "emotion", "tom"]
ENVENT_EMOTIONS = [
    "anger", "boredom", "disgust", "fear", "guilt", "joy", "neutral",
    "pride", "relief", "sadness", "shame", "surprise", "trust",
]
ENVENT_APPRAISALS = [
    "predict_event", "pleasantness", "other_responsblt", "chance_control",
    "suddenness", "familiarity", "unpleasantness", "goal_relevance",
    "self_responsblt", "predict_conseq", "goal_support", "urgency",
    "self_control", "other_control", "accept_conseq", "standards",
    "social_norms", "attention", "not_consider", "effort",
]
ENVENT_SHOTS = {
    "anger": "My husband missed an important call, because his phone was on silent AGAIN!",
    "boredom": "At work, my job is far to mind numbing and it does not challenge me.",
    "disgust": "I saw mouldy food.",
    "fear": "I was confronted by a thief.",
    "guilt": "I booked a night away with friends and my children were upset that I was going to a hotel without them.",
    "joy": "My first child was born.",
    "neutral": "I walked to the village near my home.",
    "pride": "I was recognised for doing well at work by my line manager.",
    "relief": "I found out my mam didn't need a serious surgery.",
    "sadness": "My dog died last week.",
    "shame": "I failed a maths test and the teacher called me out in front of the class.",
    "surprise": "I saw my teacher on an aeroplane!",
    "trust": "I gave my wallet to a friend.",
}
EKMAN = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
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


def _take_balanced(groups: dict[str, list[Sample]], total: int, seed: int) -> list[Sample]:
    rng = random.Random(seed)
    labels = list(groups)
    per_label = total // max(1, len(labels))
    remainder = total - per_label * len(labels)
    out = []
    for idx, label in enumerate(labels):
        pool = list(groups[label])
        rng.shuffle(pool)
        out.extend(pool[: per_label + (1 if idx < remainder else 0)])
    rng.shuffle(out)
    return out[:total]


def _take_balanced_rows(groups: dict[str, list[dict]], total: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    labels = [label for label, rows in groups.items() if rows]
    if not labels:
        return []
    per_label = total // len(labels)
    remainder = total - per_label * len(labels)
    out = []
    for idx, label in enumerate(labels):
        pool = list(groups[label])
        rng.shuffle(pool)
        out.extend(pool[: per_label + (1 if idx < remainder else 0)])
    rng.shuffle(out)
    return out[:total]


def _list_config(value: object, default: Iterable[str]) -> list[str]:
    if value is None:
        return list(default)
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return [str(part) for part in value]


def _list_value(value: object) -> list[object]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if text.startswith("[") and text.endswith("]"):
            try:
                parsed = ast.literal_eval(text)
            except (SyntaxError, ValueError):
                return [text]
            return _list_value(parsed)
        return [text]
    if isinstance(value, IterableABC) and not isinstance(value, (bytes, bytearray, dict)):
        return list(value)
    return [value]


def _read_csv_dicts(path: Path) -> list[dict[str, str]]:
    for encoding in ("utf-8-sig", "ISO-8859-1"):
        try:
            with path.open("r", encoding=encoding, newline="") as f:
                return list(csv.DictReader(f))
        except UnicodeDecodeError:
            continue
    raise UnicodeError(f"Could not decode {path}")


def _maybe_number(value: str | None) -> int | float | str | None:
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    try:
        number = float(value)
    except ValueError:
        return value
    return int(number) if number.is_integer() else number


def _clean_envent_emotion(value: str | None) -> str:
    emotion = (value or "").strip().lower()
    return "neutral" if emotion == "no-emotion" else emotion


def _envent_paths(config: dict, split: str) -> list[Path]:
    emotion_cfg = config["data"]["emotion"]
    stim_dir = Path(emotion_cfg.get("envent_dir", "data/stimuli/emotion_appraisal"))
    default_files = ["enVent_gen_Data.csv"] if split == "localizer" else ["enVent_val_Data.csv"]
    configured_files = emotion_cfg.get(f"envent_{split}_files")
    files = _list_config(configured_files, default_files)
    paths = [stim_dir / name for name in files]
    existing = [path for path in paths if path.exists()]
    if existing:
        return existing
    expected = ", ".join(str(path) for path in paths)
    raise FileNotFoundError(f"enVENT stimuli not found. Expected {expected}. Run ./download_stimuli.sh.")


def _envent_text(raw: dict[str, str], text_column: str) -> str:
    return (
        raw.get(text_column)
        or raw.get("hidden_emo_text")
        or raw.get("generated_text")
        or raw.get("text")
        or ""
    ).strip()


def _envent_text_lookup(config: dict, label_paths: list[Path], split: str, text_column: str) -> dict[tuple, tuple[str, str]]:
    """Build a text lookup for enVENT files whose labels and texts are separated.

    Some released enVENT validation files contain labels/appraisals plus a
    text_id, while the actual event text is stored in another CSV. We allow an
    explicit envent_text_files list; otherwise analysis joins against the
    localizer text file as a text source only, not as a label fallback.
    """
    emotion_cfg = config["data"]["emotion"]
    stim_dir = Path(emotion_cfg.get("envent_dir", "data/stimuli/emotion_appraisal"))
    configured_text_files = emotion_cfg.get("envent_text_files")
    if configured_text_files is not None:
        candidate_paths = [stim_dir / name for name in _list_config(configured_text_files, [])]
    elif split == "analysis":
        candidate_paths = label_paths + _envent_paths(config, "localizer")
    else:
        candidate_paths = label_paths

    lookup: dict[tuple, tuple[str, str]] = {}
    for path in dict.fromkeys(candidate_paths):
        if not path.exists():
            continue
        for raw in _read_csv_dicts(path):
            text = _envent_text(raw, text_column)
            text_id = (raw.get("text_id") or "").strip()
            round_number = (raw.get("round_number") or "").strip()
            if not text or not text_id:
                continue
            lookup.setdefault(("text_id", text_id), (text, path.name))
            if round_number:
                lookup.setdefault(("round_text_id", round_number, text_id), (text, path.name))
    return lookup


def load_envent_rows(config: dict, *, split: str = "localizer") -> list[dict]:
    emotion_cfg = config["data"]["emotion"]
    text_column = emotion_cfg.get("envent_text_column", "hidden_emo_text")
    paths = _envent_paths(config, split)
    text_lookup = _envent_text_lookup(config, paths, split, text_column)

    def collect(paths_to_read: list[Path]) -> list[dict]:
        collected = []
        for path in paths_to_read:
            for raw in _read_csv_dicts(path):
                text = _envent_text(raw, text_column)
                text_source_file = path.name
                text_id = (raw.get("text_id") or "").strip()
                round_number = (raw.get("round_number") or "").strip()
                if not text and text_id:
                    joined = text_lookup.get(("round_text_id", round_number, text_id)) or text_lookup.get(("text_id", text_id))
                    if joined is not None:
                        text, text_source_file = joined
                emotion = _clean_envent_emotion(raw.get("emotion"))
                if not text or not emotion:
                    continue
                appraisals = {
                    name: _maybe_number(raw.get(name))
                    for name in ENVENT_APPRAISALS
                    if raw.get(name) not in (None, "")
                }
                collected.append({
                    "text": text,
                    "emotion": emotion,
                    "text_id": text_id,
                    "round_number": round_number,
                    "source_file": path.name,
                    "label_source_file": path.name,
                    "text_source_file": text_source_file,
                    "appraisals": appraisals,
                })
        return collected

    rows = collect(paths)
    if not rows:
        raise ValueError("No usable enVENT rows found.")
    return rows


def _envent_prompt_settings(config: dict) -> tuple[int, list[str]]:
    emotion_cfg = config["data"]["emotion"]
    prompt_index = int(emotion_cfg.get("envent_prompt_index", 0))
    shots = _list_config(emotion_cfg.get("envent_shots"), ["joy", "sadness"])
    return prompt_index, shots


def format_envent_emotion_prompt(
    context: str,
    *,
    prompt_index: int = 0,
    shots: Iterable[str] = ("joy", "sadness"),
) -> str:
    emotion_list = (
        "Consider this list of emotions: anger, boredom, disgust, fear, guilt, joy, "
        "pride, relief, sadness, shame, surprise, trust, neutral. "
    )
    prompts = [
        "What are the inferred emotions in the following contexts?",
        emotion_list + "What are the inferred emotions in the following contexts?",
        "",
        "Guess the emotion.",
        "Decipher the emotion from the following statements: ",
        "Decipher the label for the following statements: ",
        "What is the label, for the statement? ",
        "What is the label, given the context? ",
    ]
    if prompt_index < 0 or prompt_index >= len(prompts):
        raise ValueError(f"Unsupported enVENT prompt index: {prompt_index}")
    prompt = prompts[prompt_index]
    for emotion in shots:
        shot = ENVENT_SHOTS.get(emotion)
        if shot is None:
            raise ValueError(f"Unsupported enVENT shot emotion: {emotion}")
        prompt += f" Context: {shot} Answer: {emotion}"
    return f"{prompt} Context: {context} Answer:"


def format_envent_first_word_prompt(context: str) -> str:
    prompt = "What is the first word in the following contexts?"
    prompt += " Context: My dog died last week. Answer: My"
    prompt += " Context: I saw mouldy food. Answer: I"
    return f"{prompt} Context: {context} Answer:"


def _envent_sample(row: dict, text: str, condition: str) -> Sample:
    return Sample(
        text=text,
        category="emotion",
        meta={
            "source": "envent_appraisal",
            "condition": condition,
            "emotion_label": row["emotion"],
            "text_id": row["text_id"],
            "round_number": row["round_number"],
            "raw_text": row["text"],
            "source_file": row["source_file"],
            "label_source_file": row.get("label_source_file", row["source_file"]),
            "text_source_file": row.get("text_source_file", row["source_file"]),
            "appraisals": row["appraisals"],
        },
    )


def load_language_localizer(stimuli_dir: str | Path, prompt: str) -> tuple[list[Sample], list[Sample]]:
    target, control = [], []
    files = sorted(glob.glob(str(Path(stimuli_dir) / "langloc_fmri_*.csv")))
    if not files:
        raise FileNotFoundError(f"Language localizer CSVs not found in {stimuli_dir}")
    for csv_path in files:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                condition = row[-1].strip()
                text = " ".join(w.strip().lower() for w in row[1:-1])
                sample = Sample(
                    text=prompt.format(text=text),
                    category="language",
                    meta={"source": "fedorenko_localizer", "condition": condition, "raw_text": text},
                )
                if condition == "S":
                    target.append(sample)
                elif condition == "N":
                    control.append(sample)
    return target, control


def load_reasoning_localizer(n: int, seed: int) -> tuple[list[Sample], list[Sample]]:
    rng = np.random.RandomState(seed)
    target, control = [], []
    for _ in range(n):
        a, b = rng.randint(100, 200), rng.randint(100, 200)
        op = rng.choice(["+", "-"])
        ans = a + b if op == "+" else a - b
        target.append(Sample(
            text=f"Question: Solve {a} {op} {b}?\nAnswer: {ans}",
            category="reasoning",
            meta={"source": "arithmetic_localizer", "condition": "hard"},
        ))
    rng = np.random.RandomState(seed)
    for _ in range(n):
        a, b = rng.randint(1, 20), rng.randint(1, 20)
        op = rng.choice(["+", "-"])
        ans = a + b if op == "+" else a - b
        control.append(Sample(
            text=f"Question: Solve {a} {op} {b}?\nAnswer: {ans}",
            category="reasoning",
            meta={"source": "arithmetic_localizer", "condition": "easy"},
        ))
    return target, control


def load_envent_appraisal_localizer(config: dict, prompt: str, n: int, seed: int) -> tuple[list[Sample], list[Sample]]:
    del prompt
    rows = load_envent_rows(config, split="localizer")
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["emotion"], []).append(row)
    selected = _take_balanced_rows(groups, n, seed)
    prompt_index, shots = _envent_prompt_settings(config)
    target = [
        _envent_sample(
            row,
            format_envent_emotion_prompt(row["text"], prompt_index=prompt_index, shots=shots),
            "emotion_inference",
        )
        for row in selected
    ]
    control = [
        _envent_sample(row, format_envent_first_word_prompt(row["text"]), "first_word_control")
        for row in selected
    ]
    return target, control


def load_goemotions_localizer(prompt: str, n: int, seed: int) -> tuple[list[Sample], list[Sample]]:
    from datasets import load_dataset

    rng = random.Random(seed)
    ds = load_dataset("google-research-datasets/go_emotions", "simplified", split="train")
    label_names = ds.features["labels"].feature.names
    emotional, neutral = [], []
    for item in ds:
        labels = item["labels"]
        if len(labels) != 1:
            continue
        label = label_names[labels[0]]
        text = item["text"]
        if label == "neutral":
            neutral.append(Sample(
                prompt.format(text=text), "emotion",
                {"source": "goemotions", "condition": "neutral", "raw_text": text},
            ))
            continue
        ekman = GOEMOTIONS_TO_EKMAN.get(label)
        if ekman:
            emotional.append(Sample(
                prompt.format(text=text), "emotion",
                {"source": "goemotions", "condition": "emotional", "ekman_label": ekman, "raw_text": text},
            ))
    by_label: dict[str, list[Sample]] = {}
    for sample in emotional:
        by_label.setdefault(sample.meta["ekman_label"], []).append(sample)
    target = _take_balanced({k: by_label.get(k, []) for k in EKMAN}, n, seed)
    rng.shuffle(neutral)
    return target, neutral[:len(target)]


def load_tom_localizer(bigtom_dir: str | Path, n: int, seed: int) -> tuple[list[Sample], list[Sample]]:
    rng = random.Random(seed)

    def read_condition(name: str) -> list[Sample]:
        path = Path(bigtom_dir) / name / "stories.csv"
        if not path.exists():
            raise FileNotFoundError(f"BigToM condition not found: {path}")
        rows = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(";")
                if len(parts) < 3:
                    continue
                story, question, answer = parts[:3]
                distractor = parts[3] if len(parts) >= 4 else ""
                options = {"A": answer}
                if distractor:
                    options["B"] = distractor
                rows.append(Sample(
                    text=f"{story}\nQuestion: {question}\nAnswer: {answer}",
                    category="tom",
                    meta={"source": "bigtom", "condition": name, "question": question, "answer": answer, "options": options},
                ))
        return rows

    target = read_condition("0_forward_belief_false_belief")
    control = read_condition("0_forward_belief_true_belief")
    rng.shuffle(target)
    rng.shuffle(control)
    size = min(n, len(target), len(control))
    return target[:size], control[:size]


def _prontoqa_options(options: object) -> dict[str, str]:
    if isinstance(options, dict):
        return {str(k): str(v) for k, v in options.items()}
    parsed = {}
    for idx, option in enumerate(options or []):
        label = chr(ord("A") + idx)
        text = str(option)
        if len(text) >= 2 and text[0].isalpha() and text[1] in {")", "."}:
            label = text[0].upper()
            text = text[2:].strip()
        parsed[label] = text
    return parsed or {"A": "True", "B": "False"}


def prontoqa_sample_from_item(item: dict, prompt: str) -> Sample | None:
    context = str(item.get("context", "")).strip()
    question = str(item.get("question", "")).strip()
    if not context or not question:
        full_question = str(item.get("question", "")).strip()
        if "\n" in full_question:
            context, question = full_question.rsplit("\n", 1)
    if not context or not question:
        return None
    options = _prontoqa_options(item.get("options"))
    if "A" not in options or "B" not in options:
        return None
    answer = str(item.get("answer", "")).strip()
    return Sample(
        text=prompt.format(context=context, question=question, A=options["A"], B=options["B"]),
        category="reasoning",
        meta={
            "source": "prontoqa",
            "id": item.get("id", item.get("index", "")),
            "answer": answer,
            "context": context,
            "question": question,
            "options": options,
        },
    )


def load_prontoqa_analysis(config: dict, n: int, seed: int) -> list[Sample]:
    from datasets import load_dataset

    reasoning_cfg = config["data"].get("reasoning", {})
    dataset_name = reasoning_cfg.get("prontoqa_dataset", "smoorsmith/prontoqa")
    split = reasoning_cfg.get("prontoqa_split", "test")
    prompt = config["prompts"]["reasoning_prontoqa"]
    rng = random.Random(seed)
    try:
        ds = load_dataset(dataset_name, split=split)
    except ValueError:
        ds = load_dataset(dataset_name, split="train")
    samples = []
    for item in ds:
        sample = prontoqa_sample_from_item(dict(item), prompt)
        if sample is not None:
            samples.append(sample)
    rng.shuffle(samples)
    return samples[:n]


def load_arc_analysis(config: dict, n: int, seed: int) -> list[Sample]:
    from datasets import load_dataset

    rng = random.Random(seed)
    prompt = config["prompts"].get("reasoning_mc", config["prompts"]["reasoning_arc"])
    reasoning_cfg = config["data"].get("reasoning", {})
    dataset_name = reasoning_cfg.get("arc_dataset", "allenai/ai2_arc")
    dataset_config = reasoning_cfg.get("arc_config", "ARC-Challenge")
    split = reasoning_cfg.get("arc_split", "test")
    ds = load_dataset(dataset_name, dataset_config, split=split)
    samples = []
    for item in ds:
        sample = arc_sample_from_item(dict(item), prompt)
        if sample is not None:
            samples.append(sample)
    if not samples:
        raise ValueError(f"No usable ARC samples found in {dataset_name}/{dataset_config} split {split}.")
    rng.shuffle(samples)
    return samples[:n]


def arc_sample_from_item(item: dict, prompt: str) -> Sample | None:
    question = str(item.get("question", "")).strip()
    raw_choices = item.get("choices") or {}
    raw_labels = list(raw_choices.get("label") or [])
    raw_texts = list(raw_choices.get("text") or [])
    if not question or len(raw_labels) < 2 or len(raw_labels) != len(raw_texts):
        return None
    answer_key = str(item.get("answerKey", "")).strip()
    if not answer_key:
        return None
    answer_idx = None
    for idx, label in enumerate(raw_labels):
        if _normalize_option(label) == _normalize_option(answer_key):
            answer_idx = idx
            break
    if answer_idx is None:
        for idx, text in enumerate(raw_texts):
            if _normalize_option(text) == _normalize_option(answer_key):
                answer_idx = idx
                break
    if answer_idx is None:
        return None

    labels = [_choice_label(idx) for idx in range(len(raw_texts))]
    options = {label: str(text).strip() for label, text in zip(labels, raw_texts, strict=True)}
    if any(not text for text in options.values()):
        return None
    answer_label = labels[answer_idx]
    options_text = "\n".join(f"{label}) {text}" for label, text in options.items())
    try:
        text = prompt.format(question=question, options=options_text, **options)
    except KeyError:
        if not all(label in options for label in ["A", "B", "C", "D"]):
            return None
        text = prompt.format(question=question, **options)
    return Sample(
        text=text,
        category="reasoning",
        meta={
            "source": "arc_challenge",
            "id": item.get("id", ""),
            "answer": answer_label,
            "original_answer": answer_key,
            "question": question,
            "options": options,
            "score_labels": True,
        },
    )


def load_reasoning_benchmark(config: dict, n: int, seed: int) -> list[Sample]:
    dataset = config["data"].get("reasoning", {}).get("benchmark_dataset", "prontoqa")
    if dataset == "prontoqa":
        return load_prontoqa_analysis(config, n, seed)
    if dataset in {"arc", "arc_challenge"}:
        return load_arc_analysis(config, n, seed)
    if dataset in {"prontoqa_arc", "mixed", "prontoqa_arc_challenge"}:
        n_prontoqa = n // 2
        n_arc = n - n_prontoqa
        samples = []
        samples.extend(load_prontoqa_analysis(config, n_prontoqa, seed))
        samples.extend(load_arc_analysis(config, n_arc, seed + 1))
        rng = random.Random(seed)
        rng.shuffle(samples)
        return samples[:n]
    raise ValueError(f"Unsupported reasoning benchmark dataset: {dataset}")


def load_reasoning_analysis(config: dict, n: int, seed: int) -> list[Sample]:
    dataset = config["data"].get("reasoning", {}).get("analysis_dataset", "prontoqa")
    if dataset == "prontoqa":
        return load_prontoqa_analysis(config, n, seed)
    if dataset in {"arc", "arc_challenge"}:
        return load_arc_analysis(config, n, seed)
    raise ValueError(f"Unsupported reasoning analysis dataset: {dataset}")


def load_emotion_analysis(config: dict, prompt: str, n: int, seed: int) -> list[Sample]:
    mode = config["data"]["emotion"].get("localizer", "envent_appraisal")
    if mode == "goemotions":
        target, control = load_goemotions_localizer(prompt, n, seed)
        return (target + control)[:n]
    if mode != "envent_appraisal":
        raise ValueError(f"Unsupported emotion localizer: {mode}")
    rows = load_envent_rows(config, split="analysis")
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["emotion"], []).append(row)
    selected = _take_balanced_rows(groups, n, seed)
    prompt_index, shots = _envent_prompt_settings(config)
    return [
        _envent_sample(
            row,
            format_envent_emotion_prompt(row["text"], prompt_index=prompt_index, shots=shots),
            "emotion_analysis",
        )
        for row in selected
    ]


def load_language_analysis(stimuli_dir: str | Path, prompt: str, n: int, seed: int) -> list[Sample]:
    target, _ = load_language_localizer(stimuli_dir, prompt)
    rng = random.Random(seed)
    rng.shuffle(target)
    return target[:n]


def load_language_blimp_benchmark(config: dict, n: int, seed: int) -> list[Sample]:
    """Load BLiMP-style minimal pairs for language competence/causal validation."""
    from datasets import load_dataset

    language_cfg = config["data"].get("language", {})
    dataset_name = language_cfg.get("benchmark_dataset", "nyu-mll/blimp")
    split = language_cfg.get("benchmark_split", "train")
    configs = _list_config(language_cfg.get("benchmark_configs"), [])
    rng = random.Random(seed)
    rows = []
    if configs:
        datasets = [load_dataset(dataset_name, name, split=split) for name in configs]
    else:
        try:
            datasets = [load_dataset(dataset_name, split=split)]
        except ValueError as exc:
            raise ValueError(
                "Language benchmark requires either a loadable all-config BLiMP dataset "
                "or explicit data.language.benchmark_configs entries."
            ) from exc
    for ds in datasets:
        for item in ds:
            row = dict(item)
            good = _first_present(row, ["sentence_good", "good_sentence", "grammatical_sentence", "good"])
            bad = _first_present(row, ["sentence_bad", "bad_sentence", "ungrammatical_sentence", "bad"])
            if not good or not bad:
                continue
            if rng.random() < 0.5:
                options = {"A": good, "B": bad}
                answer = "A"
            else:
                options = {"A": bad, "B": good}
                answer = "B"
            rows.append(
                Sample(
                    text="",
                    category="language",
                    meta={
                        "source": "blimp",
                        "answer": answer,
                        "options": options,
                        "phenomenon": row.get("linguistics_term") or row.get("phenomenon") or row.get("UID"),
                    },
                )
            )
    if not rows:
        raise ValueError(f"No BLiMP minimal-pair samples found in dataset {dataset_name!r}.")
    rng.shuffle(rows)
    return rows[:n]


def load_language_benchmark(config: dict, n: int, seed: int) -> list[Sample]:
    benchmark = config["data"].get("language", {}).get("benchmark", "blimp")
    if benchmark == "blimp":
        return load_language_blimp_benchmark(config, n, seed)
    raise ValueError(f"Unsupported language benchmark: {benchmark}")


def load_bigtom_analysis(config: dict, n: int, seed: int) -> list[Sample]:
    rng = random.Random(seed)
    prompts = config["prompts"]
    bigtom_dir = Path(config["data"]["tom"]["bigtom_dir"])
    files = sorted(bigtom_dir.glob("*/stories.csv"))
    if not files:
        raise FileNotFoundError(f"No BigToM condition files found under {bigtom_dir}")
    samples = []
    for path in files:
        condition = path.parent.name
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(";")
                if len(parts) < 3:
                    continue
                story, question, answer = parts[:3]
                distractor = parts[3] if len(parts) >= 4 else ""
                options = {"A": answer}
                if distractor:
                    options["B"] = distractor
                samples.append(Sample(
                    text=prompts["tom_tomi"].format(story=story, question=question),
                    category="tom",
                    meta={
                        "source": "bigtom_analysis",
                        "condition": condition,
                        "question": question,
                        "answer": answer,
                        "options": options,
                    },
                ))
    rng.shuffle(samples)
    return samples[:n]


def load_exploretom_mc_benchmark(config: dict, n: int, seed: int) -> list[Sample]:
    """Load external multiple-choice ExploreToM benchmark samples.

    This benchmark is deliberately separate from the BigToM localizer. It uses
    the enriched ExploreToM rows with explicit correct and wrong answers, so the
    causal benchmark can test held-out task decisions rather than the same
    story family used for localization.
    """
    from datasets import load_dataset

    tom_cfg = config["data"].get("tom", {})
    dataset_name = tom_cfg.get("exploretom_dataset", "PNYX/ExploreToM")
    split = tom_cfg.get("exploretom_split", "test")
    require_false_belief = bool(tom_cfg.get("exploretom_require_false_belief", True))
    balance_answers = bool(tom_cfg.get("exploretom_balance_answers", True))
    configs = _list_config(
        tom_cfg.get("exploretom_configs") or tom_cfg.get("exploretom_config"),
        ["facebook_level_1"],
    )
    rng = random.Random(seed)
    samples = []
    for config_name in configs:
        if config_name:
            ds = load_dataset(dataset_name, config_name, split=split)
            source_config = config_name
        else:
            ds = load_dataset(dataset_name, split=split)
            source_config = ""
        for row_idx, item in enumerate(ds):
            row = dict(item)
            if require_false_belief and not _exploretom_false_belief_row(row):
                continue
            sample = _exploretom_mc_sample_from_item(
                config,
                row,
                source_config=source_config,
                row_idx=row_idx,
                rng=rng,
            )
            if sample is not None:
                samples.append(sample)
    if not samples:
        raise ValueError(
            "No usable ExploreToM multiple-choice benchmark rows found. "
            "Expected rows with story/question plus expected_answers and wrong_answers."
        )
    if balance_answers:
        groups: dict[str, list[Sample]] = {}
        for sample in samples:
            groups.setdefault(_tom_answer_family(sample.meta.get("answer_text", "")), []).append(sample)
        return _take_balanced(groups, n, seed)
    rng.shuffle(samples)
    return samples[:n]


def _exploretom_false_belief_row(item: dict) -> bool:
    fields = [
        "sprop=is_false_belief_story_1st",
        "sprop=is_false_belief_story_1st_and_2nd",
        "is_false_belief_story_1st",
        "is_false_belief_story_1st_and_2nd",
    ]
    return any(_truthy(item.get(field)) for field in fields)


def _truthy(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _exploretom_mc_sample_from_item(
    config: dict,
    item: dict,
    *,
    source_config: str,
    row_idx: int,
    rng: random.Random,
) -> Sample | None:
    prompts = config["prompts"]
    tom_cfg = config["data"].get("tom", {})
    max_choices = int(tom_cfg.get("exploretom_max_choices", 4))
    if max_choices < 2:
        raise ValueError("data.tom.exploretom_max_choices must be at least 2.")
    if "tom_mc" not in prompts:
        raise KeyError("ExploreToM multiple-choice benchmark requires prompts.tom_mc.")
    story = _first_present(item, ["infilled_story", "scenario", "story", "context"])
    question = _first_present(item, ["cleaned_question", "question"])
    if not story or not question:
        return None

    correct_answers = _clean_answer_options(
        _list_value(item.get("expected_answers")) or [item.get("expected_answer") or item.get("answer")]
    )
    wrong_answers = _clean_answer_options(
        _list_value(item.get("wrong_answers")) or _list_value(item.get("option_pool"))
    )
    correct_answers = sorted(correct_answers, key=_answer_length_key)
    wrong_answers = sorted(wrong_answers, key=_answer_length_key)
    if not correct_answers or not wrong_answers:
        return None

    correct_text = correct_answers[0]
    candidates = [correct_text]
    seen = {_normalize_option(correct_text)}
    for wrong in wrong_answers:
        key = _normalize_option(wrong)
        if key and key not in seen:
            candidates.append(wrong)
            seen.add(key)
        if len(candidates) >= max_choices:
            break
    if len(candidates) < 2:
        return None

    rng.shuffle(candidates)
    labels = [_choice_label(idx) for idx in range(len(candidates))]
    options = dict(zip(labels, candidates, strict=True))
    answer_label = next(label for label, value in options.items() if _normalize_option(value) == _normalize_option(correct_text))
    options_text = "\n".join(f"{label}) {text}" for label, text in options.items())
    doc_id = (
        item.get("doc_id")
        if item.get("doc_id") is not None
        else item.get("sprop=global_idx", item.get("global_idx", row_idx))
    )
    return Sample(
        text=prompts["tom_mc"].format(story=story, question=question, options=options_text),
        category="tom",
        meta={
            "source": "exploretom_mc",
            "source_config": source_config,
            "id": f"{source_config}:{doc_id}",
            "doc_id": doc_id,
            "question": question,
            "answer": answer_label,
            "answer_text": correct_text,
            "options": options,
            "score_labels": True,
            "raw_text": story,
            "qprop_nth_order": item.get("qprop=nth_order", item.get("nth_order")),
            "story_type": item.get("param=story_type", item.get("story_type")),
        },
    )


def _clean_answer_options(values: list[object]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value or "").strip()
        if not text:
            continue
        lowered = text.lower()
        if "final answer" in lowered or "let me explain" in lowered or "\n" in text:
            continue
        if "i don't know" in lowered or "i do not know" in lowered:
            continue
        key = _normalize_option(text)
        if not key or key in seen:
            continue
        out.append(text)
        seen.add(key)
    return out


def _tom_answer_family(value: object) -> str:
    text = _normalize_option(value)
    if text in {"yes", "true"}:
        return "yes"
    if text in {"no", "false"}:
        return "no"
    if "does not know" in text or "doesn't know" in text:
        return "negative_knowledge"
    if "know" in text:
        return "positive_knowledge"
    return "other"


def _answer_length_key(value: str) -> tuple[int, int, str]:
    text = str(value)
    return (len(text.split()), len(text), text.lower())


def _choice_label(idx: int) -> str:
    if idx < 0:
        raise ValueError("Choice index must be non-negative.")
    label = ""
    idx += 1
    while idx:
        idx, rem = divmod(idx - 1, 26)
        label = chr(ord("A") + rem) + label
    return label


def _normalize_option(value: object) -> str:
    return " ".join(str(value).lower().strip().split())


def load_hf_tom_analysis(config: dict, n: int, seed: int) -> list[Sample]:
    from datasets import load_dataset

    rng = random.Random(seed)
    prompts = config["prompts"]
    samples = []
    ds = load_dataset("facebook/ExploreToM", split="train")
    for item in ds:
        story, question = item.get("infilled_story", ""), item.get("question", "")
        if story and question:
            samples.append(Sample(
                text=prompts["tom_tomi"].format(story=story, question=question),
                category="tom",
                meta={"source": "exploretom", "question": question, "answer": item.get("expected_answer", "")},
            ))
        if len(samples) >= n // 2:
            break
    ds = load_dataset("allenai/social_i_qa", split="validation", trust_remote_code=True)
    for item in ds:
        if item.get("context") and item.get("question"):
            answer_label = {"1": "A", "2": "B", "3": "C"}.get(str(item.get("label", "")).strip(), str(item.get("label", "")).strip())
            samples.append(Sample(
                text=prompts["tom_social_iqa"].format(
                    context=item["context"], question=item["question"],
                    answerA=item["answerA"], answerB=item["answerB"], answerC=item["answerC"],
                ),
                category="tom",
                meta={
                    "source": "social_iqa",
                    "question": item["question"],
                    "answer": answer_label,
                    "options": {"A": item["answerA"], "B": item["answerB"], "C": item["answerC"]},
                },
            ))
        if len(samples) >= n:
            break
    rng.shuffle(samples)
    return samples[:n]


def load_tom_analysis(config: dict, n: int, seed: int) -> list[Sample]:
    dataset = config["data"].get("tom", {}).get("analysis_dataset", "bigtom")
    if dataset == "bigtom":
        return load_bigtom_analysis(config, n, seed)
    if dataset in {"hf", "exploretom_social_iqa"}:
        return load_hf_tom_analysis(config, n, seed)
    raise ValueError(f"Unsupported ToM analysis dataset: {dataset}")


def load_tom_benchmark(config: dict, n: int, seed: int) -> list[Sample]:
    tom_cfg = config["data"].get("tom", {})
    dataset = tom_cfg.get("benchmark_dataset", tom_cfg.get("analysis_dataset", "bigtom"))
    if dataset == "bigtom":
        return load_bigtom_analysis(config, n, seed)
    if dataset in {"exploretom_mc", "pnyx_exploretom", "pnyx_exploretom_mc"}:
        return load_exploretom_mc_benchmark(config, n, seed)
    if dataset in {"hf", "exploretom_social_iqa"}:
        return load_hf_tom_analysis(config, n, seed)
    raise ValueError(f"Unsupported ToM benchmark dataset: {dataset}")


def load_localizers(config: dict, *, debug: bool = False) -> dict[str, tuple[list[Sample], list[Sample]]]:
    n = config["data"]["debug_samples"] if debug else config["data"]["samples_per_category"]
    prompts = config["prompts"]
    seed = config["data"]["seed"]
    emotion_mode = config["data"]["emotion"].get("localizer", "envent_appraisal")
    if emotion_mode == "envent_appraisal":
        emotion = load_envent_appraisal_localizer(config, prompts["emotion"], n, seed)
    elif emotion_mode == "goemotions":
        emotion = load_goemotions_localizer(prompts["emotion"], n, seed)
    elif emotion_mode == "appraisal":
        raise ValueError("Synthetic appraisal generation was removed. Use emotion.localizer: envent_appraisal.")
    else:
        raise ValueError(f"Unsupported emotion localizer: {emotion_mode}")
    return {
        "language": load_language_localizer(config["data"]["language"]["stimuli_dir"], prompts["language"]),
        "reasoning": load_reasoning_localizer(min(n, 100), seed),
        "emotion": emotion,
        "tom": load_tom_localizer(config["data"]["tom"]["bigtom_dir"], n, seed),
    }


def load_analysis_sets(config: dict, *, debug: bool = False) -> dict[str, list[Sample]]:
    n = config["data"]["debug_samples"] if debug else config["data"]["samples_per_category"]
    prompts = config["prompts"]
    seed = config["data"]["seed"]
    return {
        "language": load_language_analysis(config["data"]["language"]["stimuli_dir"], prompts["language"], n, seed),
        "reasoning": load_reasoning_analysis(config, n, seed),
        "emotion": load_emotion_analysis(config, prompts["emotion"], n, seed),
        "tom": load_tom_analysis(config, n, seed),
    }


def load_benchmark_sets(config: dict, *, debug: bool = False, domains: list[str] | None = None) -> dict[str, list[Sample]]:
    """Load labeled benchmark samples for task-level causal validation."""
    n = config["data"]["debug_samples"] if debug else config["data"]["samples_per_category"]
    prompts = config["prompts"]
    seed = config["data"]["seed"]
    requested = domains or CATEGORIES
    out: dict[str, list[Sample]] = {}
    for domain in requested:
        if domain == "language":
            out[domain] = load_language_benchmark(config, n, seed)
        elif domain == "reasoning":
            out[domain] = load_reasoning_benchmark(config, n, seed)
        elif domain == "emotion":
            out[domain] = load_emotion_analysis(config, prompts["emotion"], n, seed)
        elif domain == "tom":
            out[domain] = load_tom_benchmark(config, n, seed)
        else:
            raise ValueError(f"Unsupported benchmark domain: {domain}")
    return out


def _first_present(row: dict, keys: list[str]) -> str:
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""
