"""Feeling vocabulary for F2 ("Name the feeling").

The word list is our own choice of everyday feeling words. Where each word sits on the
mood map (valence, arousal) comes only from the NRC VAD Lexicon v2 (Mohammad 2025), never
from us. The lexicon can't be downloaded automatically, so it is optional: without it the
words are offered without positions and nothing is guessed.

Put the lexicon file (from saifmohammad.com/WebPages/nrc-vad.html) anywhere under
backend/datasets/lexicons/nrc-vad/. Its licence is non-commercial, so it is git-ignored.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

DATASETS = Path(__file__).resolve().parent.parent / "datasets"
LEXICONS = DATASETS / "lexicons"
LEXICON_DIR = next((LEXICONS / n for n in ("nrc-vad", "nrc_vad") if (LEXICONS / n).is_dir()), LEXICONS / "nrc-vad")


def lexicon_files() -> list[Path]:
    """The full-lexicon file(s): term<TAB>valence<TAB>arousal…, not the MWE, unigram or per-dimension
    splits that v2 ships beside it, and not macOS '._' resource-fork copies."""
    if not LEXICON_DIR.is_dir():
        return []
    files = [p for p in LEXICON_DIR.rglob("*.txt")
             if "vad" in p.name.lower() and not p.name.startswith("._") and "__MACOSX" not in p.parts]
    # Prefer the top-level combined file (e.g. NRC-VAD-Lexicon-v2.1.txt), then the shortest path.
    return sorted(files, key=lambda p: (not p.name.lower().startswith("nrc-vad-lexicon"), len(p.parts), p.name))

# ~100 everyday feeling words. A design choice, not data: no positions are implied here.
WORDS = """
happy joyful excited elated enthusiastic energized proud inspired amused hopeful
confident eager playful thrilled cheerful motivated determined curious delighted optimistic
calm content relaxed grateful peaceful relieved satisfied loved safe comfortable
serene tender accepted balanced rested thoughtful secure fulfilled nostalgic connected
anxious angry stressed frustrated nervous scared overwhelmed irritated annoyed worried
panicked jealous embarrassed ashamed restless tense furious afraid insecure defensive
shocked disgusted resentful impatient pressured surprised confused uncertain vulnerable hurt
sad tired lonely bored disappointed hopeless guilty exhausted empty discouraged
numb melancholy drained gloomy down helpless rejected homesick regretful heartbroken
isolated indifferent unmotivated apathetic sleepy pensive bittersweet ambivalent awkward misunderstood
""".split()

OWN_WORD = re.compile(r"^[a-z][a-z' -]{0,38}[a-z]$|^[a-z]$")


def normalize(word: str) -> str:
    return " ".join(word.strip().lower().split())


def valid_own_word(word: str) -> bool:
    return bool(OWN_WORD.match(word))


@lru_cache(maxsize=1)
def lexicon() -> dict[str, tuple[float, float]]:
    """term -> (valence, arousal) on a -1..1 scale. Empty when the lexicon isn't installed."""
    files = lexicon_files()
    if not files:
        return {}
    out: dict[str, tuple[float, float]] = {}
    for line in files[0].read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        try:
            v, a = float(parts[1]), float(parts[2])
        except ValueError:
            continue  # header row
        out[normalize(parts[0])] = (v, a)
    # v1 used 0..1; v2 uses -1..1. Put both on -1..1.
    if out and min(min(v, a) for v, a in out.values()) >= 0:
        out = {t: (2 * v - 1, 2 * a - 1) for t, (v, a) in out.items()}
    return out


def lexicon_source() -> str | None:
    files = lexicon_files()
    return files[0].name if files else None


def position(word: str) -> tuple[float, float] | None:
    return lexicon().get(normalize(word))


def quadrant(v: float, a: float) -> str:
    return ("pleasant" if v >= 0 else "unpleasant") + "-" + ("high" if a >= 0 else "low")


def vocabulary() -> dict:
    lex = lexicon()
    items, missing = [], []
    for w in WORDS:
        pos = lex.get(w)
        if lex and pos is None:
            missing.append(w)  # not in the lexicon: still offered, just unplaced
        items.append({
            "word": w,
            "valence": pos[0] if pos else None,
            "arousal": pos[1] if pos else None,
            "quadrant": quadrant(*pos) if pos else None,
        })
    return {"lexicon": lexicon_source(), "words": items, "unplaced": missing}
