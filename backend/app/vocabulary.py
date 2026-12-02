"""F4: feeling vocabulary. Descriptive counts over the words you picked in F2.

Per month: how many feelings you named, how many different words, which words were new to
you, and the Shannon entropy of the word distribution (in bits). Entropy is only reported
from MIN_FOR_ENTROPY labels up, because with a handful of labels it mostly reflects the
count. Nothing here interprets the numbers.
"""
from __future__ import annotations

import math
from collections import Counter
from datetime import datetime, timedelta, timezone

MIN_FOR_ENTROPY = 5


def entropy_bits(counts: Counter) -> float:
    n = sum(counts.values())
    return -sum((c / n) * math.log2(c / n) for c in counts.values() if c)


def summarize(words: list[str], min_for_entropy: int = MIN_FOR_ENTROPY) -> dict:
    counts = Counter(words)
    n = len(words)
    return {
        "labels": n,
        "distinct": len(counts),
        "entropy_bits": round(entropy_bits(counts), 3) if n >= min_for_entropy else None,
        "words": [{"word": w, "count": c} for w, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))],
    }


def by_month(labels: list[tuple[str, str]], tz_offset_minutes: int = 0) -> dict:
    """labels: (word, entry created_at ISO string), any order.

    tz_offset_minutes is minutes east of UTC (Bucharest in winter: 120), so months follow
    the writer's own calendar rather than UTC.
    """
    tz = timezone(timedelta(minutes=tz_offset_minutes))
    dated = sorted((datetime.fromisoformat(ts).astimezone(tz), w) for w, ts in labels)
    seen: set[str] = set()
    months: dict[str, dict] = {}
    for when, word in dated:
        key = when.strftime("%Y-%m")
        m = months.setdefault(key, {"words": [], "new_words": []})
        m["words"].append(word)
        if word not in seen:
            seen.add(word)
            m["new_words"].append(word)
    out = [{"month": key, **summarize(m["words"]), "new_words": m["new_words"]}
           for key, m in sorted(months.items(), reverse=True)]
    total = summarize([w for _, w in dated])
    return {"total": {k: total[k] for k in ("labels", "distinct", "entropy_bits")},
            "months": out, "min_for_entropy": MIN_FOR_ENTROPY}
