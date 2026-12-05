"""F13 through the API: a flagged entry gets no analysis until the writer chooses to analyse it,
and an edit checks it again. Uses a throwaway data folder and a fake model package."""
import types

import pytest
from fastapi.testclient import TestClient

from app import analysis, vault


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(vault, "DATA_DIR", tmp_path)
    monkeypatch.setattr(vault, "USERS_PATH", tmp_path / "users.json")
    monkeypatch.setattr(vault, "USERS_DIR", tmp_path / "users")
    monkeypatch.setattr(vault, "LEGACY_DB", tmp_path / "journal.sqlite3")
    monkeypatch.setattr(vault, "LEGACY_KDF", tmp_path / "kdf.json")
    mod = types.SimpleNamespace(KINDS=("mood",), ModelNotTrained=type("M", (RuntimeError,), {}))
    mod.model_dir = lambda k: (tmp_path / "mood-1") if k == "mood" else None
    mod.analyze = lambda text, only=None: {"models": {"mood": "mood-1"}, "sentences": [{"start": 0, "end": len(text), "valence": 3.0}],
                                "entry": {"valence": 3.0, "arousal": 3.0}, "shift": None}
    monkeypatch.setattr(analysis, "_ml", lambda: mod)
    from app.main import app
    c = TestClient(app)
    r = c.post("/api/auth/register", json={"username": "tester", "password": "correct horse 1"})
    assert r.status_code in (200, 201), r.text
    yield c
    c.post("/api/auth/logout")


def make(c, body):
    e = c.post("/api/entries", json={"title": "x", "body": body}).json()
    c.patch(f"/api/entries/{e['id']}", json={"status": "done"})
    return e["id"]


def test_held_until_the_writer_chooses(client):
    i = make(client, "Bad week. I want to die.")
    a = client.get(f"/api/entries/{i}/analysis").json()
    assert a["available"] is False and a["safety"] is True
    assert client.get(f"/api/entries/{i}/safety").json() == {"flagged": True, "held": True}
    assert client.get("/api/timeline").json()["entries"][0]["mood"] is None
    assert client.get("/api/timeline").json()["missing"] == []

    assert client.put(f"/api/entries/{i}/safety", json={"analyse": True}).json()["held"] is False
    a = client.get(f"/api/entries/{i}/analysis").json()
    assert a["available"] is True and a["safety_overridden"] is True

    # Editing the text checks it again.
    client.patch(f"/api/entries/{i}", json={"body": "Bad week. I want to die. Still."})
    assert client.get(f"/api/entries/{i}/analysis").json()["available"] is False


def test_ordinary_entries_are_untouched(client):
    i = make(client, "Lunch with Ana was nice.")
    a = client.get(f"/api/entries/{i}/analysis").json()
    assert a["available"] is True and a["safety_overridden"] is False
    assert client.get(f"/api/entries/{i}/safety").json() == {"flagged": False, "held": False}


def test_pattern_dismissal_roundtrip(client):
    i = make(client, "I always ruin everything. Then dinner.")
    body = {"pattern": "overgeneralization", "start": 0, "end": 25, "dismissed": True}
    assert client.put(f"/api/entries/{i}/patterns", json=body).status_code == 204
    a = client.get(f"/api/entries/{i}/analysis").json()
    assert a["pattern_dismissed"] == [{"pattern": "overgeneralization", "start": 0, "end": 25}]
    assert client.put(f"/api/entries/{i}/patterns", json=body | {"dismissed": False}).status_code == 204
    assert client.get(f"/api/entries/{i}/analysis").json()["pattern_dismissed"] == []
    assert client.put(f"/api/entries/{i}/patterns", json=body | {"pattern": "nope"}).status_code == 422
