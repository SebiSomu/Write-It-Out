"""F12: weekly reflection. One calendar week (Monday to Sunday, the writer's own time zone)
compared with the 4 weeks before it, plus one writing prompt.

Everything here is descriptive. A week usually holds a handful of entries, too few for a
significance test, so the mood comparison reports both group sizes and an effect size (Hedges' g)
and only calls a difference when the means differ by at least LEVEL, the same threshold the
mood trace uses (about the mood model's error on dev data).
"""
from datetime import date, datetime, time, timedelta, timezone
from math import sqrt
from statistics import fmean, variance

from . import markers

BASELINE_WEEKS = 4
MIN_WEEK = 2        # analysed entries this week
MIN_BASELINE = 5    # analysed entries in the 4 weeks before
LEVEL = 0.2         # same as frontend/src/lib/mood.ts


def week_start(day: date) -> date:
    return day - timedelta(days=day.weekday())


def bounds(start: date, tz_offset_minutes: int) -> tuple[datetime, datetime, datetime]:
    """(baseline start, week start, week end) as aware datetimes in the writer's time zone."""
    tz = timezone(timedelta(minutes=tz_offset_minutes))
    s = datetime.combine(start, time(0), tz)
    return s - timedelta(weeks=BASELINE_WEEKS), s, s + timedelta(days=7)


def hedges_g(a: list[float], b: list[float]) -> float | None:
    """Standardised mean difference a − b with the small-sample correction."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return None
    pooled = sqrt(((na - 1) * variance(a) + (nb - 1) * variance(b)) / (na + nb - 2))
    if pooled == 0:
        return None
    return (fmean(a) - fmean(b)) / pooled * (1 - 3 / (4 * (na + nb) - 9))


def mood(week: list[float], baseline: list[float]) -> dict:
    out = {"week_n": len(week), "baseline_n": len(baseline), "min_week": MIN_WEEK,
           "min_baseline": MIN_BASELINE, "level": LEVEL, "comparison": None}
    if len(week) < MIN_WEEK or len(baseline) < MIN_BASELINE:
        return out
    diff = fmean(week) - fmean(baseline)
    g = hedges_g(week, baseline)
    out.update(
        week_mean=round(fmean(week), 3), baseline_mean=round(fmean(baseline), 3), diff=round(diff, 3),
        g=None if g is None else round(g, 2),
        comparison="more pleasant" if diff >= LEVEL else "less pleasant" if diff <= -LEVEL else "about the same",
    )
    return out


def word_markers(week: list[dict], history: list[dict], start: datetime, own_name: str | None) -> dict | None:
    """The week's entries pooled into one text, compared with the per-entry baseline of the 30 days
    before the week (app/markers.py). Only markers marked higher or lower are returned."""
    if not week:
        return None
    pooled = {"id": -1, "body": "\n\n".join(e["body"] for e in week), "created_at": start.isoformat()}
    d = markers.describe(pooled, history, own_name)
    return {
        "words": d["words"], "min_words": d["min_words"], "min_baseline_entries": d["min_baseline_entries"],
        "compared": any(m["baseline"] is not None for m in d["markers"]) and d["words"] >= d["min_words"],
        "changed": [
            {k: m[k] for k in ("key", "label", "per_100", "words", "baseline", "z", "comparison")}
            for m in d["markers"] if m["comparison"] in ("higher", "lower")
        ],
    }


def prompt(mood_out: dict, words_out: dict | None, topics: list[dict], lowest: dict | None,
           name: str | None) -> dict:
    """One prompt, chosen by a fixed rule so the reason can be shown:
    1. the week reads less pleasant than the 4 weeks before → distanced retelling (Kross);
    2. absolutist words are higher than usual → "what would you tell a friend" (self-compassion);
    3. otherwise → expressive writing (Pennebaker), on the week's most frequent topic if any."""
    if mood_out.get("comparison") == "less pleasant" and lowest:
        return {"kind": "distanced", "entry": lowest, "name": name}
    absolutist = next((m for m in (words_out or {}).get("changed", [])
                       if m["key"] == "absolutist" and m["comparison"] == "higher"), None)
    if absolutist:
        return {"kind": "friend", "words": [w["word"] for w in absolutist["words"]][:5]}
    top = topics[0] if topics and topics[0]["count"] >= 2 else None
    return {"kind": "expressive", "topic": top["topic"] if top else None, "count": top["count"] if top else 0}
