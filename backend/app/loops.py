"""F9 stuck loops (experimental). Notices when you keep coming back to the same thing in entries
that read unpleasant and contain few cause or planning words, and offers a problem-solving prompt.

Why: brooding (passive dwelling on a problem) predicted worse depression over time, while
reflection (trying to understand or act on it) did not (Treynor, Gonzalez & Nolen-Hoeksema 2003,
Cognitive Therapy and Research 27(3), doi:10.1023/A:1023910315561). This is a heuristic, not a
detector of brooding: there is no labelled data to tune or test it on, so every number below is
a chosen value, not a fitted one. It offers a prompt and never a verdict.

The rule, for an anchor entry A (the newest entry of a possible loop):
1. A reads unpleasant: model valence below NEGATIVE (the middle of the 1-5 scale).
2. "The same thing": earlier entries in the WINDOW_DAYS before A whose word profile is similar to
   A's and share at least MIN_SHARED content words. TF-IDF is fitted on your own finished entries,
   so words you use everywhere count for little. "Similar" is relative to your own journal: the
   cosine must be among the TOP_SHARE most similar pairs of entries from the PAIR_DAYS before A
   (and at least FLOOR). A fixed cut doesn't work because cosine depends on entry length and
   style: in a test journal three entries about the same exam scored 0.17-0.24.
3. It stays unpleasant: every similar entry in that span reads unpleasant too. One pleasant entry
   on the same thing means it moved, so nothing is flagged.
4. At least MIN_ENTRIES entries in total (A included).
5. Few cause or planning words: their rate across the loop's entries is below the median rate of
   your other entries (needs MIN_BASELINE of them).

The plan names embedding similarity for step 2. TF-IDF is used instead because it needs no model
download, runs on the device and can say which words the entries share, so the writer can judge
the grouping. A pretrained sentence embedding is a follow-up (IMPROVEMENTS.md).
"""
from __future__ import annotations

import math
import re
from datetime import datetime, timedelta
from statistics import median

WINDOW_DAYS = 21
RECENT_DAYS = 7         # a loop is "current" when its newest entry is this recent
MIN_ENTRIES = 3
TOP_SHARE = 0.10        # "similar" = among your 10% most similar pairs of entries
FLOOR = 0.10            # ...and never below this cosine
PAIR_DAYS = 90          # pairs from this long before the anchor set the cut
MIN_SHARED = 2
NEGATIVE = 3.0
MIN_BASELINE = 5
MIN_WORDS = 20          # same as markers.MIN_WORDS: shorter entries make rates too jumpy
MIN_PAIRS = 28          # pairs needed for the cut (8 entries); MIN_ENTRIES + MIN_BASELINE

# Cause and planning words. Our own list, not a published or validated lexicon (LIWC's cause and
# insight dictionaries are proprietary). Shown to the writer with the words found, so it can be
# checked. "why" is left out on purpose: "why do I always..." is a brooding item in Treynor et al.
CAUSE = {
    "because", "cause", "caused", "causes", "reason", "reasons", "therefore", "hence", "due",
    "explain", "explains", "explained", "understand", "understood", "realise", "realised", "realize",
    "realized", "figured", "learned", "learnt", "lesson",
}
PLAN = {
    "plan", "plans", "planned", "planning", "decide", "decided", "decision", "try", "trying", "solve",
    "solved", "solution", "solutions", "fix", "option", "options", "step", "steps", "instead", "idea",
    "ideas", "goal", "goals", "change", "ask", "asked",
}

# Words so common in journal writing that they would make any two entries look alike. Our own
# list, added on top of spaCy's English stop words.
JOURNAL_COMMON = {
    "feel", "feels", "felt", "feeling", "today", "yesterday", "tomorrow", "day", "days", "time",
    "think", "thought", "know", "knew", "want", "wanted", "like", "really", "just", "thing", "things",
    "lot", "bit", "got", "get", "getting", "going", "went", "good", "bad", "way", "pretty", "kind",
    "maybe", "week", "night", "morning", "people",
}

PROMPT = ("You've come back to this a few times. Pick one part of it you can influence. "
          "What is one small step you could take, and when?")

WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")


def stop_words() -> set[str]:
    try:
        from spacy.lang.en.stop_words import STOP_WORDS
    except ImportError:  # spaCy missing: only our list; people/topics say how to install it
        return set(JOURNAL_COMMON)
    return set(STOP_WORDS) | JOURNAL_COMMON


def _fold(w: str) -> str:
    """Crude plural folding so "exams" matches "exam". Not a lemmatizer."""
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def words(text: str) -> list[str]:
    return WORD.findall(text.lower().replace("’", "'"))


def terms(text: str, stops: set[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for w in words(text):
        if len(w) < 3 or "'" in w or w in stops:
            continue
        t = _fold(w)
        out[t] = out.get(t, 0) + 1
    return out


def action_words(text: str) -> dict:
    ws = words(text)
    found: dict[str, int] = {}
    for w in ws:
        if w in CAUSE or w in PLAN:
            found[w] = found.get(w, 0) + 1
    n = sum(found.values())
    return {"words": len(ws), "count": n, "per_100": 100.0 * n / len(ws) if ws else 0.0, "found": found}


def vectors(docs: dict[int, dict[str, int]]) -> dict[int, dict[str, float]]:
    """Sublinear tf * smoothed idf, L2-normalised (the same weighting as scikit-learn's
    TfidfVectorizer(sublinear_tf=True))."""
    n = len(docs)
    df: dict[str, int] = {}
    for d in docs.values():
        for t in d:
            df[t] = df.get(t, 0) + 1
    out = {}
    for i, d in docs.items():
        v = {t: (1 + math.log(c)) * (math.log((1 + n) / (1 + df[t])) + 1) for t, c in d.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        out[i] = {t: x / norm for t, x in v.items()}
    return out


def similarity(a: dict[str, float], b: dict[str, float]) -> tuple[float, list[str]]:
    shared = set(a) & set(b)
    score = sum(a[t] * b[t] for t in shared)
    return score, sorted(shared, key=lambda t: -(a[t] * b[t]))


def find(entries: list[dict], now: datetime | None = None, anchor: int | None = None,
         excluded: set[int] = frozenset()) -> dict:
    """entries: finished, not-held entries as {"id", "title", "body", "created_at", "valence"}
    (valence None when not analysed). With `anchor`, only the loop ending at that entry is looked
    for; otherwise every loop whose newest entry is within RECENT_DAYS of `now`.
    `excluded`: entries the writer said aren't a loop; they never join one."""
    stops = stop_words()
    usable = [e for e in entries if e.get("valence") is not None and len(words(e["body"])) >= MIN_WORDS]
    at = {e["id"]: datetime.fromisoformat(e["created_at"]) for e in usable}
    by_id = {e["id"]: e for e in usable}
    vec = vectors({e["id"]: terms(e["body"], stops) for e in usable})
    acts = {e["id"]: action_words(e["body"]) for e in usable}
    # Shared words are shown as you wrote them most often ("statistics", not the folded "statistic").
    surface: dict[str, dict[str, int]] = {}
    for e in usable:
        for w in words(e["body"]):
            forms = surface.setdefault(_fold(w), {})
            forms[w] = forms.get(w, 0) + 1
    shown = lambda t: max(surface.get(t, {t: 1}).items(), key=lambda kv: (kv[1], kv[0]))[0]  # noqa: E731

    if anchor is not None:
        anchors = [anchor] if anchor in by_id else []
    else:
        now = now or max(at.values(), default=None)
        anchors = sorted((i for i in by_id if now and now - timedelta(days=RECENT_DAYS) <= at[i] <= now),
                         key=lambda i: at[i], reverse=True)

    def cut(a: int) -> float | None:
        """The writer's own similarity cut: the TOP_SHARE quantile of pair cosines in PAIR_DAYS."""
        recent = [i for i in by_id if at[a] - timedelta(days=PAIR_DAYS) <= at[i] <= at[a]]
        sims = sorted((similarity(vec[x], vec[y])[0] for k, x in enumerate(recent) for y in recent[k + 1:]),
                      reverse=True)
        if len(sims) < MIN_PAIRS:
            return None
        return max(FLOOR, sims[max(0, math.ceil(TOP_SHARE * len(sims)) - 1)])

    loops, used = [], set()
    for a in anchors:
        if a in used or a in excluded or by_id[a]["valence"] >= NEGATIVE:
            continue
        similar_cut = cut(a)
        if similar_cut is None:
            continue
        start = at[a] - timedelta(days=WINDOW_DAYS)
        similar = []
        for e in usable:
            i = e["id"]
            # earlier = older timestamp, or the same second and a lower id
            if i == a or not (start <= at[i] and (at[i], i) < (at[a], a)) or i in excluded:
                continue
            score, shared = similarity(vec[a], vec[i])
            if score >= similar_cut and len(shared) >= MIN_SHARED:
                similar.append((i, score, shared))
        if any(by_id[i]["valence"] >= NEGATIVE for i, _, _ in similar):
            continue  # a pleasant entry on the same thing: it isn't stuck
        if len(similar) + 1 < MIN_ENTRIES:
            continue
        ids = [a] + [i for i, _, _ in similar]
        total_words = sum(acts[i]["words"] for i in ids)
        rate = 100.0 * sum(acts[i]["count"] for i in ids) / total_words if total_words else 0.0
        others = [acts[i]["per_100"] for i in by_id if i not in ids]
        if len(others) < MIN_BASELINE:
            continue
        base = median(others)
        if rate >= base:
            continue
        shared_count: dict[str, float] = {}
        for _, score, shared in similar:
            for t in shared:
                shared_count[t] = shared_count.get(t, 0) + vec[a][t]
        found: dict[str, int] = {}
        for i in ids:
            for w, c in acts[i]["found"].items():
                found[w] = found.get(w, 0) + c
        members = sorted(ids, key=lambda i: (at[i], i))
        loops.append({
            "anchor": a,
            "entries": [{"id": i, "title": by_id[i]["title"], "created_at": by_id[i]["created_at"],
                         "valence": by_id[i]["valence"], "action_per_100": round(acts[i]["per_100"], 2)}
                        for i in members],
            "shared": [shown(t) for t in sorted(shared_count, key=lambda t: -shared_count[t])[:6]],
            "days": (at[members[-1]] - at[members[0]]).days,
            "similar_cut": round(similar_cut, 3),
            "action": {"per_100": round(rate, 2), "baseline_median": round(base, 2),
                       "baseline_entries": len(others),
                       "words": [{"word": w, "count": c} for w, c in sorted(found.items(), key=lambda kv: (-kv[1], kv[0]))]},
            "prompt": PROMPT,
        })
        used.update(ids)
    return {"loops": loops, "usable": len(usable),
            "settings": {"window_days": WINDOW_DAYS, "recent_days": RECENT_DAYS, "min_entries": MIN_ENTRIES,
                         "top_share": TOP_SHARE, "floor": FLOOR,
                         "pair_days": PAIR_DAYS, "min_shared": MIN_SHARED, "negative": NEGATIVE,
                         "min_baseline": MIN_BASELINE, "min_words": MIN_WORDS}}
