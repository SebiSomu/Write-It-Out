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
