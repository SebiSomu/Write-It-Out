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
    mod = types.SimpleNamespace(KINDS=("mood", "emotions"))
    mod.ModelNotTrained = type("ModelNotTrained", (RuntimeError,), {})
    mod.model_dir = lambda k: (tmp_path / names[k]) if names.get(k) else None

    def analyze(text):
        calls.append(text)
        return {"models": dict(names), "sentences": [{"start": 0, "end": len(text), "valence": 3.1}],
                "entry": {"valence": 3.1}, "shift": None}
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
