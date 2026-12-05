"""Feeling vocabulary for F2 ("Name the feeling").

The word list is the 144-word How We Feel / Mood Meter grid (Yale Center for Emotional
Intelligence), written down by the writer in backend/datasets/feelings/how-we-feel-emotions.txt:
one line per word, `word, pleasantness, energy`, both 1-12 (1-6 unpleasant / low energy, 7-12
pleasant / high energy). Each word's place on the map is that grid cell, placed by the writer;
it is not a rating. Grid columns and rows are put on -1..1 with (n - 6.5) / 5.5.

Words the writer types themselves take their position from the NRC VAD Lexicon v2 (Mohammad 2025)
when it is installed under backend/datasets/lexicons/nrc-vad/ (non-commercial licence,
git-ignored); otherwise they have none. If the grid file is missing, the older list of about 100
words (FALLBACK_WORDS) is offered, placed by NRC VAD as before.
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

GRID_FILE = DATASETS / "feelings" / "how-we-feel-emotions.txt"
GRID_SIZE = 12

# ~100 everyday feeling words, used only when the grid file is missing. A design choice, not data.
FALLBACK_WORDS = """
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



def _read_grid(path: Path = GRID_FILE) -> list[tuple[str, int, int]]:
    """(word, pleasantness, energy) per line. Raises ValueError naming the line on a bad file."""
    rows, seen, cells = [], set(), set()
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            raise ValueError(f"{path.name} line {n}: expected 'word, pleasantness, energy'")
        word = " ".join(parts[0].lower().split())
        try:
            x, y = int(parts[1]), int(parts[2])
        except ValueError:
            raise ValueError(f"{path.name} line {n}: the two numbers must be whole numbers") from None
        if not (1 <= x <= GRID_SIZE and 1 <= y <= GRID_SIZE):
            raise ValueError(f"{path.name} line {n}: numbers must be 1-{GRID_SIZE}")
        if word in seen:
            raise ValueError(f"{path.name} line {n}: '{word}' appears twice")
        if (x, y) in cells:
            raise ValueError(f"{path.name} line {n}: cell ({x}, {y}) is already taken")
        seen.add(word)
        cells.add((x, y))
        rows.append((word, x, y))
    return rows


GRID: dict[str, tuple[int, int]] = {w: (x, y) for w, x, y in _read_grid()} if GRID_FILE.is_file() else {}
WORDS: list[str] = list(GRID) if GRID else FALLBACK_WORDS


def grid_scale(n: int) -> float:
    """Grid column/row 1..12 -> -1..1 (6 and 7 sit either side of 0)."""
    return (n - (GRID_SIZE + 1) / 2) / ((GRID_SIZE - 1) / 2)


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
    """(valence, arousal) on -1..1: the grid cell for a grid word, else NRC VAD, else None."""
    w = normalize(word)
    if w in GRID:
        x, y = GRID[w]
        return grid_scale(x), grid_scale(y)
    return lexicon().get(w)


def quadrant(v: float, a: float) -> str:
    return ("pleasant" if v >= 0 else "unpleasant") + "-" + ("high" if a >= 0 else "low")


def vocabulary() -> dict:
    items, missing = [], []
    for w in WORDS:
        pos = position(w)
        if pos is None and lexicon():
            missing.append(w)  # not in the lexicon: still offered, just unplaced
        cell = GRID.get(w)
        items.append({
            "word": w,
            "valence": pos[0] if pos else None,
            "arousal": pos[1] if pos else None,
            "quadrant": quadrant(*pos) if pos else None,
            "col": cell[0] if cell else None,   # pleasantness 1-12, left to right
            "row": cell[1] if cell else None,   # energy 1-12, bottom to top
        })
    return {"source": "grid" if GRID else "lexicon", "grid_size": GRID_SIZE if GRID else None,
            "lexicon": lexicon_source(), "words": items, "unplaced": missing}
