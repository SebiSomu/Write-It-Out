"""F8 people: who an entry mentions, and whether entries read differently when they come up.

Names come from spaCy's English NER (PERSON entities; default model en_core_web_md, MIT licence)
plus a short list of family and partner words ("mum", "my brother"), which NER doesn't tag.
NER is wrong sometimes, so the writer can merge two names ("Mum" and "mom") or mark one as
not a person; those choices are stored and win over the model.

The mood comparison follows the plan: shown only with at least MIN_N entries on each side,
a permutation-test p-value per person, Benjamini–Hochberg correction across everyone tested,
and a bootstrap 95% interval for the size of the difference. It describes the wording of
entries; it says nothing about the person or about cause.
"""
import os
import random
import re
from functools import lru_cache
from statistics import fmean

MODEL = os.environ.get("WIO_SPACY_MODEL", "en_core_web_md")
MIN_N = 5
ALPHA = 0.05
PERMUTATIONS = 5000
BOOTSTRAPS = 2000
SEED = 7

# Family and partner words. Written by hand, not a published lexicon; they're common words that
# NER leaves out. "your mum" / "his brother" are someone else's family and are skipped.
KIN = {
    "mum", "mom", "mother", "mama", "dad", "father", "papa", "brother", "sister", "grandma",
    "grandpa", "grandmother", "grandfather", "granny", "aunt", "uncle", "cousin", "wife",
    "husband", "partner", "boyfriend", "girlfriend", "son", "daughter",
}
OTHERS = {"your", "his", "her", "their", "its", "a", "an", "the"}
WORD = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ'’-]+")


class Unavailable(Exception):
    pass


@lru_cache(maxsize=1)
def nlp():
    try:
        import spacy
    except ImportError as e:
        raise Unavailable("spaCy isn't installed in the backend's environment. "
                          f"Install it with: pip install spacy && python -m spacy download {MODEL}") from e
    try:
        # Only the parts NER needs; the rest would just cost time.
        return spacy.load(MODEL, exclude=["lemmatizer", "textcat"])
    except OSError as e:
        raise Unavailable(f"The spaCy model {MODEL} isn't downloaded. "
                          f"Download it with: python -m spacy download {MODEL}") from e


def key(name: str) -> str:
    """Grouping key: lowercase, possessive and surrounding punctuation removed."""
    k = re.sub(r"['’]s$", "", name.strip()).strip(" .,'’\"")
    return " ".join(k.lower().split())


def kin_mentions(text: str) -> list[tuple[str, str, int, int]]:
    out = []
    prev = ""
    for m in WORD.finditer(text):
        w = m.group().lower().rstrip("'’")
        base = re.sub(r"['’]s$", "", w)
        if base in KIN and prev not in OTHERS:
            out.append((base, m.group(), m.start(), m.end()))
        prev = w
    return out


def extract(text: str) -> list[tuple[str, str, int, int]]:
    """(key, surface, start, end) for each mention, without overlaps. Raises Unavailable."""
    doc = nlp()(text)
    found = []
    for ent in doc.ents:
        if ent.label_ != "PERSON":
            continue
        k = key(ent.text)
        if k and any(c.isalpha() for c in k):
            found.append((k, ent.text, ent.start_char, ent.end_char))
    taken = [(s, e) for _, _, s, e in found]
    for k, surface, s, e in kin_mentions(text):
        if not any(s < te and ts < e for ts, te in taken):  # "Grandma" may already be a PERSON
            found.append((k, surface, s, e))
    return sorted(found, key=lambda m: m[2])


def name_pattern(spellings: list[str]) -> "re.Pattern | None":
    """Whole-word, case-sensitive match for any of these spellings (possessive 's allowed)."""
    names = sorted({re.sub(r"['’]s$", "", s.strip()) for s in spellings if s.strip()}, key=len, reverse=True)
    if not names:
        return None
    return re.compile(r"(?<![\w])(?:" + "|".join(re.escape(n) for n in names) + r")(?![\w])")


# ---------- statistics ----------

try:  # numpy comes with the ML package; without it the same tests run in plain Python, slower.
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


def permutation_p(a: list[float], b: list[float], rng: random.Random, n: int = PERMUTATIONS) -> float:
    """Two-sided p-value for a difference in means, by shuffling group labels."""
    if np is not None:
        g = np.random.default_rng(rng.getrandbits(32))
        pooled = np.asarray(a + b)
        k, m = len(a), len(b)
        observed = abs(pooled[:k].mean() - pooled[k:].mean())
        idx = np.argsort(g.random((n, k + m)), axis=1)[:, :k]
        sa = pooled[idx].sum(axis=1)
        diffs = np.abs(sa / k - (pooled.sum() - sa) / m)
        return float((np.count_nonzero(diffs >= observed - 1e-12) + 1) / (n + 1))
    observed = abs(fmean(a) - fmean(b))
    pooled = a + b
    k, m = len(a), len(b)
    total = sum(pooled)
    hits = 0
    for _ in range(n):
        rng.shuffle(pooled)
        sa = sum(pooled[:k])
        if abs(sa / k - (total - sa) / m) >= observed - 1e-12:
            hits += 1
    return (hits + 1) / (n + 1)


def bootstrap_ci(a: list[float], b: list[float], rng: random.Random, n: int = BOOTSTRAPS) -> tuple[float, float]:
    """Percentile 95% interval for mean(a) - mean(b), resampling each group."""
    if np is not None:
        g = np.random.default_rng(rng.getrandbits(32))
        A, B = np.asarray(a), np.asarray(b)
        d = A[g.integers(0, len(A), (n, len(A)))].mean(axis=1) - B[g.integers(0, len(B), (n, len(B)))].mean(axis=1)
        lo, hi = np.percentile(d, [2.5, 97.5])
        return float(lo), float(hi)
    diffs = sorted(fmean(rng.choices(a, k=len(a))) - fmean(rng.choices(b, k=len(b))) for _ in range(n))
    return diffs[int(0.025 * n)], diffs[int(0.975 * n) - 1]


def bh(pvals: list[float]) -> list[float]:
    """Benjamini–Hochberg adjusted p-values, in the input order."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        running = min(running, pvals[i] * m / rank)
        adj[i] = running
    return adj


def compare(groups: dict[str, set[int]], valence: dict[int, float]) -> dict[str, dict]:
    """For each person, entries mentioning them vs. all other analysed entries."""
    rng = random.Random(SEED)
    out: dict[str, dict] = {}
    tested = []
    for k, ids in groups.items():
        a = [valence[i] for i in ids if i in valence]
        b = [v for i, v in valence.items() if i not in ids]
        res = {"n_with": len(a), "n_without": len(b), "tested": False}
        if len(a) >= MIN_N and len(b) >= MIN_N:
            lo, hi = bootstrap_ci(a, b, rng)
            res.update(tested=True, diff=round(fmean(a) - fmean(b), 3), ci=[round(lo, 3), round(hi, 3)],
                       p=permutation_p(a, b, rng))
            tested.append(k)
        out[k] = res
    for k, q in zip(tested, bh([out[k]["p"] for k in tested])):
        out[k]["q"] = round(q, 4)
        out[k]["p"] = round(out[k]["p"], 4)
        out[k]["clear"] = q < ALPHA
    return out
