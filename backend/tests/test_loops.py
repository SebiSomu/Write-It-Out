"""F9 stuck loops: the heuristic's rules, one at a time, and the API round trip."""
import types
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from app import analysis, loops, vault

T0 = datetime(2026, 11, 1, 20, 0, tzinfo=timezone.utc)

EXAM = ("The exam results came out and my grade in statistics was low again. I keep replaying the "
        "statistics exam questions and the grade, the lecturer, the exam hall. Statistics exam, grade, again.")
OTHER = [
    "Went hiking with Ana up the mountain trail. The weather was cold but the view from the ridge was lovely "
    "and we ate sandwiches at the top before heading down.",
    "Cooked a big pot of soup with lentils and carrots, then watched a film with my brother. Because of the rain "
    "we stayed in and decided to plan a trip for spring.",
    "Work meeting about the new website design. We picked colours and fonts and I explained my idea for the "
    "menu, so the next step is a prototype.",
    "Read two chapters of the novel on the train. The detective finally found the letter in the attic and the "
    "plot changed direction completely.",
    "Cleaned the flat, sorted laundry, and called grandma, who told stories about her garden and the plum "
    "trees. Because it was sunny I tried planting basil on the balcony.",
]


def entry(i, body, days, valence, title=""):
    return {"id": i, "title": title or f"e{i}", "body": body, "created_at": (T0 + timedelta(days=days)).isoformat(),
            "valence": valence}


def history(*loop_entries):
    base = [entry(100 + k, b, -30 + k, 3.4) for k, b in enumerate(OTHER)]
    return base + list(loop_entries)


def test_three_unpleasant_entries_on_one_thing_make_a_loop():
    es = history(entry(1, EXAM, 0, 2.6), entry(2, EXAM + " Still stuck.", 4, 2.7), entry(3, "Again: " + EXAM, 8, 2.5))
    out = loops.find(es, T0 + timedelta(days=9))
    assert len(out["loops"]) == 1
    loop = out["loops"][0]
    assert [e["id"] for e in loop["entries"]] == [1, 2, 3] and loop["anchor"] == 3
    assert {"exam", "statistics", "grade"} <= set(loop["shared"])
    assert loop["action"]["per_100"] < loop["action"]["baseline_median"]
    assert loop["days"] == 8 and loop["prompt"] == loops.PROMPT


def test_two_entries_are_not_enough():
    es = history(entry(1, EXAM, 0, 2.6), entry(3, EXAM, 8, 2.5))
    assert loops.find(es, T0 + timedelta(days=9))["loops"] == []


def test_a_pleasant_entry_on_the_same_thing_breaks_it():
    es = history(entry(1, EXAM, 0, 2.6), entry(2, EXAM, 4, 3.3), entry(3, EXAM, 8, 2.5), entry(4, EXAM, 6, 2.6))
    assert loops.find(es, T0 + timedelta(days=9))["loops"] == []


def test_the_newest_entry_must_read_unpleasant():
    es = history(entry(1, EXAM, 0, 2.6), entry(2, EXAM, 4, 2.7), entry(3, EXAM, 8, 3.2))
    assert loops.find(es, T0 + timedelta(days=9))["loops"] == []


def test_entries_outside_the_window_do_not_count():
    es = history(entry(1, EXAM, -30, 2.6), entry(2, EXAM, 4, 2.7), entry(3, EXAM, 8, 2.5))
    assert loops.find(es, T0 + timedelta(days=9))["loops"] == []


def test_old_loops_are_not_current_but_can_be_asked_for_by_entry():
    es = history(entry(1, EXAM, 0, 2.6), entry(2, EXAM, 4, 2.7), entry(3, EXAM, 8, 2.5))
    assert loops.find(es, T0 + timedelta(days=20))["loops"] == []
    assert len(loops.find(es, anchor=3)["loops"]) == 1
    assert loops.find(es, anchor=2)["loops"] == []   # entry 2 has only one earlier match


def test_cause_and_plan_words_cancel_it():
    planful = (EXAM + " Because I understand the reason now, I decided to plan a fix: ask the tutor, try a "
               "study plan, change my steps and solve one option at a time.")
    es = history(entry(1, planful, 0, 2.6), entry(2, planful, 4, 2.7), entry(3, planful, 8, 2.5))
    assert loops.find(es, T0 + timedelta(days=9))["loops"] == []


def test_needs_a_baseline_of_other_entries():
    es = [entry(100, OTHER[0], -20, 3.4), entry(1, EXAM, 0, 2.6), entry(2, EXAM, 4, 2.7), entry(3, EXAM, 8, 2.5)]
    assert loops.find(es, T0 + timedelta(days=9))["loops"] == []


def test_dismissed_and_unanalysed_entries_never_join():
    es = history(entry(1, EXAM, 0, 2.6), entry(2, EXAM, 4, 2.7), entry(3, EXAM, 8, 2.5))
    assert loops.find(es, T0 + timedelta(days=9), excluded={2})["loops"] == []
    es[-2]["valence"] = None
    assert loops.find(es, T0 + timedelta(days=9))["loops"] == []


def test_unrelated_entries_share_little():
    stops = loops.stop_words()
    vec = loops.vectors({k: loops.terms(b, stops) for k, b in enumerate(OTHER + [EXAM])})
    for k in range(len(OTHER)):
        assert loops.similarity(vec[k], vec[len(OTHER)])[0] < loops.FLOOR


def test_similarity_cut_is_relative_to_the_journal():
    es = history(entry(1, EXAM, 0, 2.6), entry(2, EXAM, 4, 2.7), entry(3, EXAM, 8, 2.5))
    loop = loops.find(es, T0 + timedelta(days=9))["loops"][0]
    assert loops.FLOOR <= loop["similar_cut"] <= 1.0


def test_too_few_entries_for_a_cut():
    es = history(entry(1, EXAM, 0, 2.6), entry(2, EXAM, 4, 2.7), entry(3, EXAM, 8, 2.5))[2:]  # 6 entries, 15 pairs
    assert loops.find(es, T0 + timedelta(days=9))["loops"] == []


def test_plural_folding():
    assert loops._fold("exams") == "exam" and loops._fold("worries") == "worry"
    assert loops._fold("class") == "class" and loops._fold("bus") == "bus"


# ---------- API ----------

@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(vault, "DATA_DIR", tmp_path)
    monkeypatch.setattr(vault, "USERS_PATH", tmp_path / "users.json")
    monkeypatch.setattr(vault, "USERS_DIR", tmp_path / "users")
    monkeypatch.setattr(vault, "LEGACY_DB", tmp_path / "journal.sqlite3")
    monkeypatch.setattr(vault, "LEGACY_KDF", tmp_path / "kdf.json")
    mod = types.SimpleNamespace(KINDS=("mood",), ModelNotTrained=type("M", (RuntimeError,), {}))
    mod.model_dir = lambda k: (tmp_path / "mood-1") if k == "mood" else None
    # Fake mood: exam entries read unpleasant, everything else pleasant.
    v = lambda text: 2.6 if "exam" in text else 3.4  # noqa: E731
    mod.analyze = lambda text, only=None: {"models": {"mood": "mood-1"},
                                "sentences": [{"start": 0, "end": len(text), "valence": v(text)}],
                                "entry": {"valence": v(text), "arousal": 3.0}, "shift": None}
    monkeypatch.setattr(analysis, "_ml", lambda: mod)
    from app.main import app
    c = TestClient(app)
    assert c.post("/api/auth/register", json={"username": "tester", "password": "correct horse 1"}).status_code in (200, 201)
    yield c
    c.post("/api/auth/logout")


def test_api_finds_dismisses_and_restores(client):
    ids = []
    for body in OTHER + [EXAM, EXAM + " Again.", "Once more. " + EXAM]:
        e = client.post("/api/entries", json={"title": "t", "body": body}).json()
        client.patch(f"/api/entries/{e['id']}", json={"status": "done"})
        ids.append(e["id"])
    first = client.get("/api/loops").json()
    assert first["available"] is True and first["loops"] == [] and len(first["missing"]) == len(ids)
    for i in ids:
        client.get(f"/api/entries/{i}/analysis")
    out = client.get("/api/loops").json()
    assert [e["id"] for e in out["loops"][0]["entries"]] == ids[-3:]
    assert client.get("/api/loops", params={"entry_id": ids[-1]}).json()["loops"][0]["anchor"] == ids[-1]

    assert client.put("/api/loops", json={"entries": ids[-3:], "dismissed": True}).status_code == 204
    out = client.get("/api/loops").json()
    assert out["loops"] == [] and out["dismissed"] == ids[-3:]
    assert client.get("/api/export").json()["loop_dismissals"] == ids[-3:]
    client.put("/api/loops", json={"entries": ids[-3:], "dismissed": False})
    assert len(client.get("/api/loops").json()["loops"]) == 1
