"""Caching and the 'unavailable' path, with a fake model package (no torch needed)."""
import json
import sqlite3
import sys
import types
from pathlib import Path

import pytest

from app import analysis, db


@pytest.fixture
def con():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = ON")
    c.executescript(db.SCHEMA)
    c.execute("INSERT INTO entries (id, body, created_at, updated_at) VALUES (1, 'Hi. Bye.', 'x', 'x')")
    yield c
    c.close()


def fake_inference(tmp_path: Path, names: dict):
    calls = []
    calls_parts = []
    mod = types.SimpleNamespace(KINDS=("mood", "emotions", "topics", "patterns", "needs"))
    mod.calls_parts = calls_parts
    mod.ModelNotTrained = type("ModelNotTrained", (RuntimeError,), {})
    mod.model_dir = lambda k: (tmp_path / names[k]) if names.get(k) else None

    def analyze(text, only=None):
        calls.append(text)
        out = {"models": dict(names), "sentences": [{"start": 0, "end": len(text)}],
               "entry": None, "shift": None, "topics": None, "patterns": None, "needs": None}
        run = [k for k in ("mood", "emotions", "topics", "patterns", "needs") if names.get(k) and (only is None or k in only)]
        calls_parts.append(tuple(run))
        if "mood" in run:
            out["sentences"][0]["valence"] = 3.1
            out["entry"] = {"valence": 3.1}
        if "emotions" in run:
            out["sentences"][0]["emotions"] = [{"label": "joy", "p": 0.9, "above": True}]
        if "needs" in run:
            out["needs"] = {"labels": {}, "default_threshold": 0.9}
        return out
    mod.analyze = analyze
    return mod, calls


def use(monkeypatch, mod):
    monkeypatch.setattr(analysis, "_ml", lambda: mod)


def test_computes_once_then_uses_cache(con, tmp_path, monkeypatch):
    mod, calls = fake_inference(tmp_path, {"mood": "mood-1"})
    use(monkeypatch, mod)
    a = analysis.get(con, 1, "Hi. Bye.")
    b = analysis.get(con, 1, "Hi. Bye.")
    assert a == b and len(calls) == 1


def test_recomputes_when_text_changes(con, tmp_path, monkeypatch):
    mod, calls = fake_inference(tmp_path, {"mood": "mood-1"})
    use(monkeypatch, mod)
    analysis.get(con, 1, "Hi. Bye.")
    analysis.get(con, 1, "Hi. Bye. Again.")
    assert len(calls) == 2


def test_recomputes_when_a_new_model_is_trained(con, tmp_path, monkeypatch):
    names = {"mood": "mood-1"}
    mod, calls = fake_inference(tmp_path, names)
    use(monkeypatch, mod)
    analysis.get(con, 1, "Hi. Bye.")
    names["emotions"] = "emotions-1"
    analysis.get(con, 1, "Hi. Bye.")
    assert len(calls) == 2


def test_no_models_is_unavailable_not_invented(con, tmp_path, monkeypatch):
    mod, calls = fake_inference(tmp_path, {})
    use(monkeypatch, mod)
    with pytest.raises(analysis.Unavailable, match="trained"):
        analysis.get(con, 1, "Hi. Bye.")
    assert calls == [] and con.execute("SELECT COUNT(*) FROM analyses").fetchone()[0] == 0


def test_missing_package_is_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "writeitout_ml", None)  # import fails
    with pytest.raises(analysis.Unavailable, match="pip install"):
        analysis.current_models()


def test_deleting_the_entry_deletes_its_analysis(con, tmp_path, monkeypatch):
    mod, _ = fake_inference(tmp_path, {"mood": "mood-1"})
    use(monkeypatch, mod)
    analysis.get(con, 1, "Hi. Bye.")
    con.execute("DELETE FROM entries WHERE id = 1")
    assert con.execute("SELECT COUNT(*) FROM analyses").fetchone()[0] == 0


def test_about_reads_model_json(tmp_path, monkeypatch):
    d = tmp_path / "mood-1"
    d.mkdir()
    (d / "model.json").write_text(json.dumps({"trained_on": "EmoBank writer train", "epoch": 3,
                                              "dev": {"valence": {"pearson_r": 0.678}}}))
    mod, _ = fake_inference(tmp_path, {"mood": "mood-1"})
    use(monkeypatch, mod)
    assert analysis.about()["mood"]["dev"]["valence"]["pearson_r"] == 0.678


def test_topic_corrections_win():
    final_topics = analysis.final_topics
    found = [{"topic": "work"}, {"topic": "health"}]
    assert final_topics(found, {}) == {"work", "health"}
    assert final_topics(found, {"health": False, "food": True}) == {"work", "food"}
    assert final_topics([], {"sleep": False}) == set()



def test_parts_are_computed_only_when_asked(con, tmp_path, monkeypatch):
    mod, calls = fake_inference(tmp_path, {"mood": "mood-1", "emotions": "emo-1", "needs": "needs-1"})
    use(monkeypatch, mod)
    a = analysis.get(con, 1, "Hi. Bye.", ("emotions",))
    assert mod.calls_parts == [("emotions",)]
    assert a["sentences"][0]["emotions"][0]["label"] == "joy" and "valence" not in a["sentences"][0]
    assert a["pending"] == ["mood", "needs"] and a["models"]["mood"] is None
    b = analysis.get(con, 1, "Hi. Bye.", analysis.FAST)
    assert mod.calls_parts[-1] == ("mood",) and b["pending"] == ["needs"]
    assert b["entry"] == {"valence": 3.1} and b["sentences"][0]["emotions"]  # earlier part kept
    c = analysis.get(con, 1, "Hi. Bye.")
    assert mod.calls_parts[-1] == ("needs",) and c["pending"] == [] and c["needs"]
    analysis.get(con, 1, "Hi. Bye.")
    assert len(calls) == 3  # all cached now


def test_cached_checks_only_the_requested_parts(con, tmp_path, monkeypatch):
    mod, _ = fake_inference(tmp_path, {"mood": "mood-1", "needs": "needs-1"})
    use(monkeypatch, mod)
    analysis.get(con, 1, "Hi. Bye.", ("mood",))
    models = analysis.current_models()
    assert analysis.cached(con, 1, "Hi. Bye.", models, ("mood",))["entry"] == {"valence": 3.1}
    assert analysis.cached(con, 1, "Hi. Bye.", models) is None
    assert analysis.cached(con, 1, "Hi. Bye. Changed.", models, ("mood",)) is None


def test_a_new_model_recomputes_only_its_part(con, tmp_path, monkeypatch):
    names = {"mood": "mood-1", "needs": "needs-1"}
    mod, _ = fake_inference(tmp_path, names)
    use(monkeypatch, mod)
    analysis.get(con, 1, "Hi. Bye.")
    names["mood"] = "mood-2"
    r = analysis.get(con, 1, "Hi. Bye.")
    assert mod.calls_parts[-1] == ("mood",) and r["models"] == {
        "mood": "mood-2", "emotions": None, "topics": None, "patterns": None, "needs": "needs-1"}


def test_a_removed_model_clears_its_part(con, tmp_path, monkeypatch):
    names = {"mood": "mood-1", "needs": "needs-1"}
    mod, _ = fake_inference(tmp_path, names)
    use(monkeypatch, mod)
    analysis.get(con, 1, "Hi. Bye.")
    assert mod.calls_parts == [("mood",), ("needs",)]  # fast parts and needs are run separately
    del names["needs"]
    r = analysis.get(con, 1, "Hi. Bye.")
    assert r["needs"] is None and r["models"]["needs"] is None and len(mod.calls_parts) == 2


def test_rows_cached_before_parts_still_count(con, tmp_path, monkeypatch):
    mod, calls = fake_inference(tmp_path, {"mood": "mood-1"})
    use(monkeypatch, mod)
    old = {"models": {"mood": "mood-1"}, "sentences": [{"start": 0, "end": 8, "valence": 2.0}],
           "entry": {"valence": 2.0}, "shift": None}
    con.execute("INSERT INTO analyses (entry_id, text_hash, models, result, created_at) VALUES (1, ?, ?, ?, 'x')",
                (analysis.text_hash("Hi. Bye."), json.dumps({"mood": "mood-1", "emotions": None, "topics": None,
                 "patterns": None, "needs": None}), json.dumps(old)))
    assert analysis.get(con, 1, "Hi. Bye.")["entry"] == {"valence": 2.0} and calls == []


def test_parse_parts():
    assert analysis.parse_parts(None) == analysis.KINDS
    assert analysis.parse_parts("mood, emotions,mood") == ("mood", "emotions")
    with pytest.raises(ValueError):
        analysis.parse_parts("mood,vibes")



def test_fast_parts_are_not_held_up_by_needs(tmp_path, monkeypatch):
    """While needs is computing for one entry, the fast parts of another entry still run."""
    import threading
    path = tmp_path / "j.sqlite3"
    setup = sqlite3.connect(path)
    setup.executescript(db.SCHEMA)
    setup.execute("INSERT INTO entries (id, body, created_at, updated_at) VALUES (1, 'Hi. Bye.', 'x', 'x')")
    setup.execute("INSERT INTO entries (id, body, created_at, updated_at) VALUES (2, 'Yo. Ok.', 'x', 'x')")
    setup.commit()
    setup.close()

    def connect():
        c = sqlite3.connect(path, check_same_thread=False)
        c.row_factory = sqlite3.Row
        return c
    mod, _ = fake_inference(tmp_path, {"mood": "mood-1", "needs": "needs-1"})
    started, release = threading.Event(), threading.Event()
    plain = mod.analyze

    def slow_needs(text, only=None):
        if only and "needs" in only:
            started.set()
            assert release.wait(5)
        return plain(text, only)
    mod.analyze = slow_needs
    use(monkeypatch, mod)
    t = threading.Thread(target=lambda: analysis.get(connect(), 2, "Yo. Ok.", ("needs",)))
    t.start()
    assert started.wait(5)  # needs is now running, holding the needs lock
    r = analysis.get(connect(), 1, "Hi. Bye.", ("mood",))
    assert r["entry"] == {"valence": 3.1} and r["pending"] == ["needs"]
    release.set()
    t.join(5)
    assert analysis.cached(connect(), 2, "Yo. Ok.", analysis.current_models(), ("needs",))["needs"]
