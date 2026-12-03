"""F12 weekly reflection: week bounds, the mood comparison and the prompt rule."""
from datetime import date

from app import weekly


def test_week_starts_on_monday_in_local_time():
    assert weekly.week_start(date(2026, 12, 3)) == date(2026, 11, 30)   # Thursday → Monday
    assert weekly.week_start(date(2026, 11, 30)) == date(2026, 11, 30)
    base, start, end = weekly.bounds(date(2026, 11, 30), 120)
    assert start.isoformat() == "2026-11-30T00:00:00+02:00"
    assert (end - start).days == 7 and (start - base).days == 28


def test_mood_needs_enough_entries_on_both_sides():
    out = weekly.mood([3.4], [3.0] * 10)
    assert out["comparison"] is None and out["week_n"] == 1
    out = weekly.mood([3.4, 3.5], [3.0] * 4)
    assert out["comparison"] is None


def test_mood_uses_the_level_threshold():
    base = [2.9, 3.0, 3.1, 3.0, 3.0]
    assert weekly.mood([3.1, 3.1], base)["comparison"] == "about the same"
    up = weekly.mood([3.3, 3.4], base)
    assert up["comparison"] == "more pleasant" and up["g"] > 0
    assert weekly.mood([2.7, 2.6], base)["comparison"] == "less pleasant"


def test_hedges_g_matches_a_hand_computation():
    # means 2 and 0, both sample variances 1 → pooled SD 1, d = 2, J = 1 − 3/(4·6 − 9) = 0.8
    g = weekly.hedges_g([1.0, 2.0, 3.0], [-1.0, 0.0, 1.0])
    assert abs(g - 2 * 0.8) < 1e-9
    assert weekly.hedges_g([1.0], [1.0, 2.0]) is None
    assert weekly.hedges_g([1.0, 1.0], [1.0, 1.0]) is None


def test_prompt_rule():
    less = {"comparison": "less pleasant"}
    same = {"comparison": "about the same"}
    low = {"id": 7, "title": "Bad day", "created_at": "x"}
    absolutist = {"changed": [{"key": "absolutist", "comparison": "higher",
                               "words": [{"word": "always", "count": 3}, {"word": "never", "count": 1}]}]}
    topics = [{"topic": "work", "count": 3, "new": False}]

    assert weekly.prompt(less, absolutist, topics, low, "Sebi") == {"kind": "distanced", "entry": low, "name": "Sebi"}
    assert weekly.prompt(same, absolutist, topics, low, None) == {"kind": "friend", "words": ["always", "never"]}
    assert weekly.prompt(same, None, topics, low, None) == {"kind": "expressive", "topic": "work", "count": 3}
    assert weekly.prompt(same, None, [{"topic": "work", "count": 1, "new": True}], None, None)["topic"] is None
    # Less pleasant but no analysed entry to point at falls through to the next rule.
    assert weekly.prompt(less, None, [], None, None)["kind"] == "expressive"


def test_word_markers_pool_the_week():
    hist = [{"id": i, "body": "The weather was fine and the walk was long today. " * 3,
             "created_at": f"2026-11-{10 + i:02d}T10:00:00+00:00"} for i in range(6)]
    week = [{"id": 99, "body": "I always fail. I never get it right. Everything I do is wrong, always. " * 2,
             "created_at": "2026-12-01T10:00:00+00:00"}]
    _, start, _ = weekly.bounds(date(2026, 11, 30), 0)
    out = weekly.word_markers(week, hist + week, start, None)
    assert out["compared"]
    keys = {m["key"]: m["comparison"] for m in out["changed"]}
    assert keys.get("absolutist") == "higher" and keys.get("i_me") == "higher"
    assert weekly.word_markers([], hist, start, None) is None
