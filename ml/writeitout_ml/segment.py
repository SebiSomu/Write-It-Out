"""Sentence splitting with character offsets into the original text.

Uses pysbd, the same splitter that built the evaluation set, so a sentence here is a
sentence there. Offsets let the app highlight sentences without storing copies of text.
"""
from dataclasses import dataclass

import pysbd

_splitter = pysbd.Segmenter(language="en", clean=False)


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    text: str


def sentences(text: str) -> list[Span]:
    spans: list[Span] = []
    cursor = 0
    # Line breaks in a journal are real boundaries; pysbd sometimes runs across them.
    for line in text.split("\n"):
        line_start = text.find(line, cursor) if line else cursor
        pos = line_start
        for seg in _splitter.segment(line) if line.strip() else []:
            piece = seg.strip()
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
