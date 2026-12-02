"""Loaders for the training and evaluation data. All scales are 1-5 (EmoBank's SAM scale)."""
import csv
from dataclasses import dataclass
from pathlib import Path

from .paths import DATASETS_DIR


@dataclass(frozen=True)
class Example:
    id: str
    text: str
    valence: float
    arousal: float


def load_emobank(split: str, perspective: str = "writer", root: Path | None = None) -> list[Example]:
    """EmoBank (Buechel & Hahn 2017), one of the official train/dev/test splits.

    Write It Out models the *writer's* feeling, so the default is the writer ratings
    (emobank_writer.csv), not the combined file.
    """
    if split not in {"train", "dev", "test"}:
        raise ValueError(f"unknown split {split!r}")
    name = {"writer": "emobank_writer.csv", "reader": "emobank_reader.csv", "combined": "emobank.csv"}[perspective]
    path = (root or DATASETS_DIR) / name
    out = []
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] != split or not r["text"].strip() or not r["V"] or not r["A"]:
                continue
            out.append(Example(r["id"], r["text"], float(r["V"]), float(r["A"])))
    return out


def load_eval_set(root: Path | None = None) -> list[Example]:
    """The 400-sentence Write It Out evaluation set, skipped rows removed.

    Note: eval_labels.csv was labeled by Claude (an LLM), not by humans.
    """
    path = (root or DATASETS_DIR) / "eval_set" / "eval_labels.csv"
    out = []
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["skip"].strip() or not r["valence"] or not r["arousal"]:
                continue
            out.append(Example(r["sentence_id"], r["text"], float(r["valence"]), float(r["arousal"])))
    return out


# ---------- F5: emotion categories ----------

# GoEmotions label order (label_ids index into this list). Checked against the data files:
# every id maps to exactly one name across train/dev/test.
EMOTIONS = (
    "admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion", "curiosity",
    "desire", "disappointment", "disapproval", "disgust", "embarrassment", "excitement", "fear",
    "gratitude", "grief", "joy", "love", "nervousness", "optimism", "pride", "realization", "relief",
    "remorse", "sadness", "surprise", "neutral",
)


@dataclass(frozen=True)
class LabeledText:
    id: str
    text: str
    labels: tuple[str, ...]


def load_goemotions(split: str, root: Path | None = None) -> list[LabeledText]:
    """GoEmotions (Demszky et al. 2020), the rater-agreement-filtered official split."""
    if split not in {"train", "dev", "test"}:
        raise ValueError(f"unknown split {split!r}")
    out = []
    with open((root or DATASETS_DIR) / f"goemotions_{split}.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            ids = [int(i) for i in r["label_ids"].split(",") if i.strip()]
            if not r["text"].strip() or not ids:
                continue
            labels = tuple(EMOTIONS[i] for i in ids)
            if labels != tuple(r["labels"].split(",")):
                raise ValueError(f"label ids and names disagree in row {r['id']}")
            out.append(LabeledText(r["id"], r["text"], labels))
    return out


def load_eval_set_emotions(root: Path | None = None) -> list[LabeledText]:
    """Emotion labels of the eval set (0-3 GoEmotions labels per sentence; labeled by Claude, an LLM)."""
    path = (root or DATASETS_DIR) / "eval_set" / "eval_labels.csv"
    out = []
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            labels = tuple(l.strip() for l in r["emotions"].split(";") if l.strip())
            if r["skip"].strip() or not labels:
                continue
            unknown = set(labels) - set(EMOTIONS)
            if unknown:
                raise ValueError(f"{r['sentence_id']}: not GoEmotions labels: {sorted(unknown)}")
            out.append(LabeledText(r["sentence_id"], r["text"], labels))
    return out
