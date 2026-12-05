"""F8 check: topic labels on your own entries and the evaluation against them."""
import types

import pytest
from fastapi.testclient import TestClient

from app import analysis, topic_eval, vault


def test_metrics_and_too_few():
    preds = [{"work"}, {"work", "family"}, set(), {"sleep"}]
    gold = [{"work"}, {"work"}, {"family"}, {"sleep"}]
    m = topic_eval.evaluate(preds, gold)
    assert m["per_topic"]["work"] == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 2, "predicted": 2}
    assert m["per_topic"]["family"]["f1"] == 0.0 and m["macro_over"] == 3
    assert m["macro_f1"] == round((1 + 0 + 1) / 3, 3)
    assert m["exact_match"] == 0.5 and m["macro_f1_ci"] is None   # too few entries for an interval
    assert m["too_few"] == ["family", "sleep", "work"]


def test_bootstrap_interval_contains_the_estimate():
    preds = [{"work"}] * 10 + [{"family"}] * 10
    gold = [{"work"}] * 8 + [{"family"}] * 2 + [{"family"}] * 9 + [{"work"}]
    m = topic_eval.evaluate(preds, gold)
    lo, hi = m["micro_f1_ci"]
    assert lo <= m["micro_f1"] <= hi


def test_no_labels_no_metrics():
    assert topic_eval.evaluate([], []) is None


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(vault, "DATA_DIR", tmp_path)
    monkeypatch.setattr(vault, "USERS_PATH", tmp_path / "users.json")
    monkeypatch.setattr(vault, "USERS_DIR", tmp_path / "users")
    monkeypatch.setattr(vault, "LEGACY_DB", tmp_path / "journal.sqlite3")
    monkeypatch.setattr(vault, "LEGACY_KDF", tmp_path / "kdf.json")
    mod = types.SimpleNamespace(KINDS=("topics",), ModelNotTrained=type("M", (RuntimeError,), {}))
    mod.model_dir = lambda k: (tmp_path / "topics-1") if k == "topics" else None

    def analyze(text, only=None):
        found = [{"topic": "work", "score": 0.9, "threshold": 0.5, "start": 0, "end": len(text)}] if "boss" in text else []
        return {"models": {"topics": "topics-1"}, "sentences": [{"start": 0, "end": len(text)}],
                "entry": None, "shift": None, "topics": found, "patterns": None, "needs": None}
    mod.analyze = analyze
    monkeypatch.setattr(analysis, "_ml", lambda: mod)
    from app.main import app
    c = TestClient(app)
    assert c.post("/api/auth/register", json={"username": "tester", "password": "correct horse 1"}).status_code < 300
    yield c
    c.post("/api/auth/logout")


def make(c, body):
    e = c.post("/api/entries", json={"title": "t", "body": body}).json()
    c.patch(f"/api/entries/{e['id']}", json={"status": "done"})
    return e["id"]


def test_label_flow_and_evaluation(client):
    a = make(client, "My boss kept me late.")
    b = make(client, "Dinner with mum and dad.")
    held = make(client, "I want to kill myself.")
    s = client.get("/api/topic-labels").json()
    assert s["total"] == 2 and s["labelled"] == 0 and sorted(s["queue"]) == sorted([a, b])
    assert held not in s["queue"]
    assert client.put(f"/api/topic-labels/{a}", json={"topics": ["work"]}).status_code == 204
    assert client.put(f"/api/topic-labels/{b}", json={"topics": ["family", "food"]}).status_code == 204
    assert client.put(f"/api/topic-labels/{b}", json={"topics": ["nonsense"]}).status_code == 422
    s = client.get("/api/topic-labels").json()
    assert s["labelled"] == 2 and s["queue"] == []
    ev = client.get("/api/topic-labels/evaluation").json()
    assert sorted(ev["missing"]) == sorted([a, b])         # no topics analysis yet
    for i in (a, b):
        client.get(f"/api/entries/{i}/analysis?parts=topics")
    ev = client.get("/api/topic-labels/evaluation").json()
    m = ev["metrics"]
    assert ev["missing"] == [] and m["n"] == 2
    assert m["per_topic"]["work"]["f1"] == 1.0 and m["per_topic"]["family"]["recall"] == 0.0
    assert ev["disagreements"] == [{"id": b, "title": "t", "model": [], "yours": ["family", "food"]}]


def test_editing_the_entry_makes_the_label_stale(client):
    a = make(client, "My boss kept me late.")
    client.put(f"/api/topic-labels/{a}", json={"topics": ["work"]})
    client.patch(f"/api/entries/{a}", json={"body": "My boss kept me late again."})
    s = client.get("/api/topic-labels").json()
    assert s["labelled"] == 0 and s["stale"] == [a] and s["queue"] == [a]
    assert client.delete(f"/api/topic-labels/{a}").status_code == 204
    assert client.get("/api/topic-labels").json()["stale"] == []
