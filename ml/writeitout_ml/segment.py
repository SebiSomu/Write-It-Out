"""Sentence splitting with character offsets into the original text.

Uses pysbd, the same splitter that built the evaluation set, so a sentence here is a
sentence there. Offsets let the app highlight sentences without storing copies of text.

One fix on top, for journal text (journal=True, the default): pysbd never splits before "I"
when the word ending the sentence is on its abbreviation list, and that list holds ordinary
words ("me" for Maine, "is", "ok", "no", "ill"...). So "He told me. I cried." came out as one
sentence. We split again where a lowercase word of 2+ letters ends in . ! or ? and the next
word is "I". Capitalised abbreviations (Dr., Mr., Jan.) and dotted ones (e.g.) are untouched;
"vs." is kept as an abbreviation.

Since 2026-12-04 training and evaluation use it too, so entries and training data are split the
same way. It changed 320 of 2,530 Therapist Q&A questions (372 more sentences) and 20 of 1,471
Lemotif answers. journal=False gives plain pysbd, to reproduce results reported before that date.
"""
import re
from dataclasses import dataclass

import pysbd

_splitter = pysbd.Segmenter(language="en", clean=False)
_BEFORE_I = re.compile(r"(?:(?<=^)|(?<=\s))([a-z]{2,}[.!?])\s+(?=I\b)")
_KEEP = {"vs"}
# Part of the backend cache key: changing how entries are split re-analyses them once.
VERSION = "pysbd+before-I-1"


def _resplit(piece: str) -> list[str]:
    out, last = [], 0
    for m in _BEFORE_I.finditer(piece):
        if m.group(1)[:-1] in _KEEP:
            continue
        out.append(piece[last:m.end(1)])
        last = m.end(1)
    out.append(piece[last:])
    return [p.strip() for p in out if p.strip()]


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    text: str


def sentences(text: str, journal: bool = True) -> list[Span]:
    spans: list[Span] = []
    cursor = 0
    # Line breaks in a journal are real boundaries; pysbd sometimes runs across them.
    for line in text.split("\n"):
        line_start = text.find(line, cursor) if line else cursor
        pos = line_start
        segs = _splitter.segment(line) if line.strip() else []
        pieces = [p for s in segs for p in (_resplit(s) if journal else [s.strip()])]
        for piece in pieces:
            if not piece:
                continue
            start = text.find(piece, pos)
            if start < 0:  # pysbd changed the text; fall back to the rest of the line
                continue
            end = start + len(piece)
            spans.append(Span(start, end, piece))
            pos = end
        cursor = line_start + len(line) + 1
    return spans
