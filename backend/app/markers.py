"""F7: language markers. Word counts compared with your own recent writing, never interpreted.

Sources (word lists are taken from these, not invented):
- I-talk vs "my": Tackman et al. (2019), J Pers Soc Psychol 116(5), doi:10.1037/pspp0000187.
  The small depression link held for subjective (I) and objective (me) first-person pronouns,
  not for possessive ones (my), so they are counted separately. Reflexive "myself" isn't one of
  the three types the abstract names, so it is left out.
- Absolutist words: Al-Mosaiwi & Johnstone (2018), Clin Psychol Sci, doi:10.1177/2167702617747074,
  the 19-word dictionary (their Table S2). The list below matches three independent reproductions
  of that table and everything the paper's text says about it (e.g. "definitely" in, "anything" and
  "need" moved out); the supplement itself couldn't be downloaded to check it word by word.
  The paper discounts negations ("not completely"), qualifiers ("almost completely") and greetings
  ("hello everyone"). Their exact phrase list wasn't available, so the short lists below are our
  implementation of those three rules.
- Own name: distanced self-talk is referring to yourself by your own name or non-first-person
  pronouns (Orvell, Kross et al. 2021, Clin Psychol Sci 9(1), doi:10.1177/2167702620951539).
  "You/he/she" about yourself can't be told apart from talk about others, so only your own name
  is counted, and only if you've set it.

Group-level findings don't say anything about one person, so each marker is shown only next to
your own baseline (your entries from the 30 days before), as "higher", "lower" or "about the same".
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta
from statistics import fmean, stdev

I_ME = {"i", "me", "i'm", "i've", "i'd", "i'll"}
MY = {"my", "mine"}
ABSOLUTIST = {
    "absolutely", "all", "always", "complete", "completely", "constant", "constantly", "definitely",
    "entire", "ever", "every", "everyone", "everything", "full", "must", "never", "nothing",
    "totally", "whole",
}
NEGATIONS = {"not", "no", "never"}  # plus any word ending in n't ("isn't always")
QUALIFIERS = {"almost", "nearly"}
GREETINGS = {"hello", "hi", "hey"}

BASELINE_DAYS = 30
MIN_BASELINE_ENTRIES = 5
MIN_WORDS = 20          # shorter entries make per-100-word rates too jumpy
Z_DIFFERENT = 1.0       # |z| at or above this is described as higher/lower

WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")


def tokens(text: str) -> list[tuple[str, int, int]]:
    """Lower-cased words with character offsets; curly apostrophes count as straight ones."""
    flat = text.lower().replace("’", "'").replace("‘", "'")
    return [(m.group(), m.start(), m.end()) for m in WORD.finditer(flat)]


def _discounted(prev: str | None, word: str) -> bool:
    if prev is None:
        return False
    if prev in NEGATIONS or prev.endswith("n't"):
        return True
    if prev in QUALIFIERS:
        return True
    return word == "everyone" and prev in GREETINGS


def count(text: str, own_name: str | None = None) -> dict:
    toks = tokens(text)
    name = own_name.strip().lower() if own_name and own_name.strip() else None
    found: dict[str, list[tuple[str, int, int]]] = {"i_me": [], "my": [], "absolutist": [], "own_name": []}
    prev = None
    for word, start, end in toks:
        if word in I_ME:
            found["i_me"].append((word, start, end))
        elif word in MY:
            found["my"].append((word, start, end))
        if word in ABSOLUTIST and not _discounted(prev, word):
            found["absolutist"].append((word, start, end))
        if name and word == name:
            found["own_name"].append((word, start, end))
        prev = word
    return {"words": len(toks), "found": found if name else {k: v for k, v in found.items() if k != "own_name"}}


def rate(n: int, words: int) -> float:
    return 100.0 * n / words if words else 0.0


LABELS = {
    "i_me": "I and me",
    "my": "My and mine",
    "absolutist": "Absolutist words",
    "own_name": "Your own name",
}


def describe(entry: dict, history: list[dict], own_name: str | None = None) -> dict:
    """entry/history items: {"id", "body", "created_at"}. history may include the entry itself."""
    now = datetime.fromisoformat(entry["created_at"])
    window = [h for h in history
              if h["id"] != entry["id"] and now - timedelta(days=BASELINE_DAYS) <= datetime.fromisoformat(h["created_at"]) < now]
    counted = count(entry["body"], own_name)
    words = counted["words"]
    base = [count(h["body"], own_name) for h in window]
    base = [b for b in base if b["words"] >= MIN_WORDS]

    markers = []
    for key, hits in counted["found"].items():
        r = rate(len(hits), words)
        rates = [rate(len(b["found"][key]), b["words"]) for b in base]
        baseline = z = comparison = None
        if len(rates) >= MIN_BASELINE_ENTRIES:
            mean, sd = fmean(rates), stdev(rates)
            baseline = {"entries": len(rates), "days": BASELINE_DAYS, "mean_per_100": round(mean, 2), "sd": round(sd, 2)}
            if words >= MIN_WORDS:
                if sd > 0:
                    z = round((r - mean) / sd, 2)
                    comparison = "higher" if z >= Z_DIFFERENT else "lower" if z <= -Z_DIFFERENT else "usual"
                else:
                    comparison = "usual" if r == mean else ("higher" if r > mean else "lower")
        words_found: dict[str, int] = {}
        for w, _, _ in hits:
            shown = (own_name.strip() if key == "own_name" and own_name
                     else "I" + w[1:] if key == "i_me" and w.startswith("i") else w)
            words_found[shown] = words_found.get(shown, 0) + 1
        markers.append({
            "key": key, "label": LABELS[key], "count": len(hits), "per_100": round(r, 2),
            "words": [{"word": w, "count": c} for w, c in sorted(words_found.items(), key=lambda kv: (-kv[1], kv[0]))],
            "spans": [[s, e] for _, s, e in hits],
            "baseline": baseline, "z": z, "comparison": comparison,
        })
    return {"words": words, "min_words": MIN_WORDS, "min_baseline_entries": MIN_BASELINE_ENTRIES,
            "baseline_candidates": len(window), "markers": markers}
