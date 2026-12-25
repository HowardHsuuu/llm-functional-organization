"""Readers for localizers and behavioral tasks. See sources.json for provenance."""

import csv
import io
import json
import random
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .datasets import cached
from .pairs import PromptPair
from .presets import Choice


def _unique(groups):
    for key, rows in groups.items():
        groups[key] = list(dict.fromkeys(row for row in rows if row.strip()))
        if not groups[key]:
            raise ValueError(f"No usable rows for {key}. Check your corpus files.")
    return groups


def language(directory=None, *, data_dir=None):
    """Fedorenko LangLoc, lowercased 12-word sentences and nonword sequences."""
    paths = (
        sorted(Path(directory).glob("langloc_fmri_*.csv"))
        if directory is not None
        else cached("langloc", data_dir)
    )
    groups = {"sentences": [], "nonwords": []}
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            next(reader, None)
            for row in reader:
                if len(row) < 3:
                    continue
                key = {"S": "sentences", "N": "nonwords"}.get(row[-1].strip())
                if key:
                    groups[key].append(" ".join(s.strip().lower() for s in row[1:-1]))
    return _unique(groups)


def arithmetic():
    """Reconstruct Jamaa et al.'s MD contrast, including repetitions and worked answers."""
    groups = {}
    for name, start, stop in (("hard", 100, 200), ("easy", 1, 20)):
        rng = np.random.RandomState(42)
        texts = []
        for _ in range(100):
            a, b = rng.randint(start, stop, size=2)
            op = rng.choice(["+", "-"])
            answer = a + b if op == "+" else a - b
            texts.append(f"Question: Solve {a} {op} {b}?\nAnswer: {answer}")
        groups[name] = texts
    return groups


def tomloc(*, data_dir=None, questions=False):
    """Saxe Lab false-belief and false-photograph stories, optionally with questions."""
    groups = {"false_belief": [], "false_photograph": []}
    with ZipFile(cached("tomloc", data_dir)[0]) as archive:
        for name, code in zip(groups, "bp", strict=True):
            for i in range(1, 11):
                stem = f"tomloc/{i}{code}"
                story = archive.read(stem + "_story.txt").decode()
                text = " ".join(story.split())
                if questions:
                    question = archive.read(stem + "_question.txt").decode().replace("\r", "")
                    text += "\nQuestion: " + " ".join(question.split("\n\n")[0].split())
                groups[name].append(text)
    return _unique(groups)


def pain(*, data_dir=None):
    """The emotion-pain and physical-pain story sets from Jamaa et al."""
    return _unique(
        {
            path.stem: path.read_text(encoding="utf-8-sig").splitlines()
            for path in cached("pain", data_dir)
        }
    )


def bigtom_pairs(*, data_dir=None):
    """BigToM forward belief with the initial belief omitted. Clean is aware."""
    pairs = []
    with cached("bigtom", data_dir)[0].open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.reader(stream, delimiter=";"):
            parts = row[0].split(".")
            if len(parts) != 6 or len(row) < 12 or row[8] == row[11]:
                raise ValueError("Unexpected BigToM forward-belief row")
            story = ".".join(parts[:3] + [parts[4]]) + ". "
            question = f"\nQuestion: {row[5]}\nAnswer:"
            pairs.append(
                PromptPair(
                    story + row[1] + question,
                    story + row[2] + question,
                    " " + row[8],
                    " " + row[11],
                )
            )
    return tuple(pairs)


def bigtom(conditions=None, *, data_dir=None):
    """Read completed stories from prepared conditions or the official master table."""
    if conditions is None:
        pairs = bigtom_pairs(data_dir=data_dir)
        return {
            "false_belief": [p.corrupted + p.foil for p in pairs],
            "true_belief": [p.clean + p.answer for p in pairs],
        }
    groups = {}
    for name in ("false_belief", "true_belief"):
        path = Path(conditions) / f"0_forward_belief_{name}" / "stories.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            groups[name] = [
                f"{row[0]}\nQuestion: {row[1]}\nAnswer: {row[2]}"
                for row in csv.reader(stream, delimiter=";")
                if len(row) >= 3 and row[0].strip().lower() != "story"
            ]
    return _unique(groups)


def envent(path=None, *, data_dir=None):
    """Apply two instructions to the same crowd-enVENT events. Ignore respondent fields."""
    if path is None:
        with ZipFile(cached("envent", data_dir)[0]) as archive:
            raw = archive.read("corpus/crowd-enVent_generation.tsv")
    else:
        raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    delimiter = "\t" if "\t" in text.partition("\n")[0] else ","
    groups = {"emotion": [], "first_word": []}
    for row in csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter):
        event = (
            row.get("hidden_emo_text") or row.get("generated_text") or row.get("text") or ""
        ).strip()
        if event:
            groups["emotion"].append(f"Infer the emotion. Context: {event}\nAnswer:")
            groups["first_word"].append(f"Give the first word. Context: {event}\nAnswer:")
    return _unique(groups)


def blimp(*, data_dir=None):
    """Two BLiMP distractor-agreement paradigms in one-prefix format."""
    items = []
    for path in cached("blimp", data_dir):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                items.append(
                    Choice(
                        row["one_prefix_prefix"],
                        " " + row["one_prefix_word_good"],
                        " " + row["one_prefix_word_bad"],
                    )
                )
    return tuple(items)


def tomi(*, data_dir=None, mental_only=True):
    """ToMi story questions with their original answer alternatives."""
    items = []
    with cached("tomi", data_dir)[0].open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if mental_only and row["qTypeTomOrNot"] != "True":
                continue
            options = json.loads(row["cands"])
            correct = int(row["correct"])
            if len(options) != 2 or options[correct] != row["answer"]:
                raise ValueError("Unexpected ToMi choices")
            prompt = f"{row['story']}\nQuestion: {row['question']}\nAnswer:"
            items.append(Choice(prompt, " " + row["answer"], " " + options[1 - correct]))
    return tuple(items)


def _math_rows(data_dir):
    with cached("math", data_dir)[0].open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def math_mc(*, data_dir=None, level=None):
    """MATH multiple-choice test questions in the version used by Jamaa et al."""
    if level is not None and (type(level) is not int or not 1 <= level <= 5):
        raise ValueError("level must be an integer from 1 to 5")
    items = []
    for row in _math_rows(data_dir):
        if level is not None and row["Level"] != f"Level {level}":
            continue
        choices = "\n".join(f"{k}. {row[k]}" for k in "ABCD")
        prompt = f"{row['Question']}\n{choices}\nAnswer:"
        foils = tuple(" " + k for k in "ABCD" if k != row["Answer"])
        items.append(Choice(prompt, " " + row["Answer"], foils))
    return tuple(items)


def math_difficulty(*, data_dir=None, seed=42):
    """Exploratory MATH contrast. Match level 5 and 1 counts within each subject."""
    rng = random.Random(seed)
    pools = {}
    seen = set()
    for row in _math_rows(data_dir):
        question = row["Question"].strip()
        if row["Level"] not in ("Level 1", "Level 5") or question in seen:
            continue
        seen.add(question)
        groups = pools.setdefault(row["Type"], {"Level 5": [], "Level 1": []})
        groups[row["Level"]].append(question)
    result = {"hard": [], "easy": []}
    for groups in pools.values():
        count = min(map(len, groups.values()))
        for key, level in (("hard", "Level 5"), ("easy", "Level 1")):
            result[key].extend(rng.sample(groups[level], count))
    if not result["hard"]:
        raise ValueError("No subjects with both MATH difficulty levels")
    order = rng.sample(range(len(result["hard"])), len(result["hard"]))
    return {key: [questions[i] for i in order] for key, questions in result.items()}
