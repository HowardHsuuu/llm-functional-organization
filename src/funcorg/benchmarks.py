"""Convert annotated benchmarks to contrast texts and scored choices."""

import csv
import io
import json
import random
from collections import defaultdict
from hashlib import sha256
from zipfile import ZipFile

from .datasets import cached
from .modularity import _group


def _key(text):
    return sha256(" ".join(text.split()).casefold().encode()).hexdigest()[:24]


def _choice(question, options, answer):
    labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(options)]
    if len(set(options)) != len(options) or not 2 <= len(options) <= len(labels):
        raise ValueError("Expected distinct multiple-choice alternatives")
    lines = [f"{label}) {text}" for label, text in zip(labels, options, strict=True)]
    return {
        "prompt": "\n".join([question, *lines, "Answer:"]),
        "correct": " " + labels[answer],
        "incorrect": [" " + k for i, k in enumerate(labels) if i != answer],
    }


def _blimp(source, data_dir, seed):
    rng = random.Random(seed)
    seen = set()
    for path in cached(source, data_dir):
        with path.open(encoding="utf-8") as stream:
            for i, line in enumerate(stream):
                row = json.loads(line)
                good, bad = row["sentence_good"], row["sentence_bad"]
                if good in seen or bad in seen:
                    continue
                seen.update((good, bad))
                answer = rng.randrange(2)
                options = [bad, good] if answer else [good, bad]
                yield {
                    "id": f"{source}/{i}",
                    "group": _group({"paradigm": row["UID"], "source_pairID": row["pairID"]}, i),
                    "target": good,
                    "control": bad,
                    "test": _choice("Which sentence is grammatical?", options, answer),
                }


def _envent(source, data_dir):
    def read(archive, split):
        raw = archive.read(f"corpus/crowd-enVent_{split}.tsv")
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
        return csv.DictReader(io.StringIO(text, newline=""), delimiter="\t")

    with ZipFile(cached(source, data_dir)[0]) as archive:
        validation = {r["text_id"] for r in read(archive, "validation")}
        events, reserved, labels = {}, set(), defaultdict(set)
        for row in read(archive, "generation"):
            event = row["hidden_emo_text"].strip()
            if not event:
                continue
            key = _key(event)
            events[key] = event
            labels[key].add(row["emotion"])
            if row["text_id"] in validation:
                reserved.add(key)
    # Keep every copy of a rated event out of the generation subset.
    options = sorted(set().union(*labels.values()))
    for key, event in events.items():
        if (key in reserved) != (source == "envent_validation") or len(labels[key]) != 1:
            continue
        label = next(iter(labels[key]))
        prompt = f"Infer the emotion. Context: {event}"
        yield {
            "id": f"{source}/{key}",
            "group": key,
            "target": prompt + "\nAnswer:",
            "control": f"Give the first word. Context: {event}\nAnswer:",
            "test": _choice(prompt, options, options.index(label)),
        }


def _exploretom(row, rng):
    if not (
        row["sprop=is_false_belief_story_1st"] or row["sprop=is_false_belief_story_1st_and_2nd"]
    ):
        return None

    def alternatives(values):
        return sorted({v.strip() for v in values if v.strip()}, key=lambda v: (len(v), v))

    correct = alternatives(row["expected_answers"])
    seen = {_key(v) for v in correct}
    if not correct:
        return None
    options = correct[:1]
    for text in alternatives(row["wrong_answers"]):
        if _key(text) not in seen:
            seen.add(_key(text))
            options.append(text)
        if len(options) == 4:
            break
    if len(options) < 2:
        return None
    rng.shuffle(options)
    story = row["infilled_story"]
    question = f"{story}\nQuestion: {row['cleaned_question']}"
    return {"group": _key(story), "test": _choice(question, options, options.index(correct[0]))}


def _parquet(source, data_dir, seed):
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(f"{source} needs PyArrow. Install with pip install '.[parquet]'") from exc

    rng = random.Random(seed)
    for i, row in enumerate(pq.read_table(cached(source, data_dir)[0]).to_pylist()):
        if source == "exploretom":
            fields = _exploretom(row, rng)
            if fields is None:
                continue
        elif source == "arc_challenge":
            options = row["choices"]
            answer = options["label"].index(row["answerKey"])
            fields = {"test": _choice(row["question"], options["text"], answer)}
        elif source == "prontoqa":
            context = row["context"]
            question = f"{context}\nQuestion: {row['question']}"
            labels, texts = zip(*(x.split(") ", 1) for x in row["options"]), strict=True)
            fields = {
                "group": _key(context),
                "test": _choice(question, texts, labels.index(row["answer"])),
            }
        else:
            raise ValueError(f"Unknown benchmark {source!r}")
        yield {"id": f"{source}/{i}", **fields}
