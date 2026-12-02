import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import markers as m

def words(found, key): return [w for w, _, _ in found[key]]

# counting
f = m.count("I think I'm fine, but my mum says I always worry. Not always though, almost completely. Hello everyone!")["found"]
assert words(f, "i_me") == ["i", "i'm", "i"]
assert words(f, "my") == ["my"]
assert words(f, "absolutist") == ["always"]            # "not always", "almost completely", "hello everyone" discounted
assert "own_name" not in f
f = m.count("It isn’t always bad. Everything is a lot. Sebi, you can do this.", own_name="Sebi")["found"]
assert words(f, "absolutist") == ["everything"] and words(f, "own_name") == ["sebi"]
text = "Me and myself."
f = m.count(text)["found"]; assert words(f, "i_me") == ["me"]   # reflexive not counted
s, e = f["i_me"][0][1:]; assert text[s:e].lower() == "me"

# baseline
t0 = datetime(2026, 12, 2, 20, tzinfo=timezone.utc)
filler = " ".join(["the day was long and the walk was nice"] * 3)   # 27 words, no markers
def entry(i, days_ago, body): return {"id": i, "body": body, "created_at": (t0 - timedelta(days=days_ago)).isoformat()}
hist = [entry(i, i, filler + (" I" * (i % 2))) for i in range(1, 7)]     # 6 entries, rates vary a little
hist.append(entry(99, 45, filler))                                        # outside 30 days
hist.append(entry(98, 2, "too short"))                                    # under MIN_WORDS
now = entry(100, 0, filler + " I I I I I always always")
d = m.describe(now, hist + [now])
assert d["baseline_candidates"] == 7 and d["words"] == 34
by = {x["key"]: x for x in d["markers"]}
assert by["i_me"]["baseline"]["entries"] == 6 and by["i_me"]["comparison"] == "higher" and by["i_me"]["z"] > 1
assert by["absolutist"]["comparison"] == "higher" and by["absolutist"]["words"] == [{"word": "always", "count": 2}]
assert by["my"]["comparison"] == "usual" and by["my"]["count"] == 0
few = m.describe(now, hist[:3])
assert all(x["baseline"] is None and x["comparison"] is None for x in few["markers"])   # fewer than 5 baseline entries
print("markers OK")
