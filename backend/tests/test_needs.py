"""F10 needs: per-label thresholds from the writer's answers, and the API round trip."""
import types

import pytest
from fastapi.testclient import TestClient

from app import analysis, needs, vault


def test_default_until_enough_answers_of_both_kinds():
    assert needs.fit([], 0.9)["source"] == "default"
    few = [(0.95, True)] * 5
    assert needs.fit(few, 0.9) == {"threshold": 0.9, "source": "default", "answers": 5, "fits": 5,
                                   "doesnt_fit": 0, "agrees_default": 1.0, "agrees": None}
    one_sided = [(0.95, True)] * 5 + [(0.97, False)]
    assert needs.fit(one_sided, 0.9)["source"] == "default"  # only one "doesn't fit"


def test_fitted_threshold_moves_toward_the_answers():
    # The writer says high scores below 0.97 don't fit: the threshold should rise above them.
    answers = [(0.91, False), (0.93, False), (0.95, False), (0.98, True), (0.99, True), (0.985, True)]
    out = needs.fit(answers, 0.9)
    assert out["source"] == "yours" and 0.95 < out["threshold"] <= 0.98
    assert out["agrees"] == 1.0 and out["agrees_default"] == 0.5
    # Lower: the writer marks needs that scored 0.6-0.8 as fitting.
    answers = [(0.6, True), (0.7, True), (0.8, True), (0.2, False), (0.3, False), (0.1, False)]
    out = needs.fit(answers, 0.9)
    assert 0.5 <= out["threshold"] <= 0.6 and out["agrees"] == 1.0


def test_threshold_stays_in_range_and_ties_keep_the_default():
    answers = [(0.1, True), (0.2, True), (0.05, False), (0.06, False), (0.3, True), (0.07, False)]
    # The best split (0.085) is below the allowed range; clamped to 0.5 it agrees no better than
    # the default, so the default stays. A threshold is never fitted outside [LOW, HIGH].
    out = needs.fit(answers, 0.9)
    assert out["threshold"] == 0.9 and needs.LOW <= out["threshold"] <= needs.HIGH
    # All candidates agree equally: keep the default.
    mixed = [(0.92, True), (0.92, False), (0.5, True), (0.5, False), (0.7, True), (0.7, False)]
    assert needs.fit(mixed, 0.9)["threshold"] == 0.9


def test_thresholds_per_label():
    rows = [{"label": "autonomy_frustrated", "score": s, "fits": f}
            for s, f in [(0.91, 0), (0.93, 0), (0.95, 0), (0.98, 1), (0.99, 1), (0.985, 1)]]
    th = needs.thresholds(rows + [{"label": "bogus", "score": 1, "fits": 1}], 0.9)
    assert set(th) == set(needs.LABELS)
    assert th["autonomy_frustrated"]["source"] == "yours" and th["competence_satisfied"]["source"] == "default"


# ---------- API ----------

SCORES = {"autonomy_satisfied": 0.2, "autonomy_frustrated": 0.96, "competence_satisfied": 0.1,
          "competence_frustrated": 0.7, "relatedness_satisfied": 0.3, "relatedness_frustrated": 0.05}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(vault, "DATA_DIR", tmp_path)
    monkeypatch.setattr(vault, "USERS_PATH", tmp_path / "users.json")
    monkeypatch.setattr(vault, "USERS_DIR", tmp_path / "users")
    monkeypatch.setattr(vault, "LEGACY_DB", tmp_path / "journal.sqlite3")
    monkeypatch.setattr(vault, "LEGACY_KDF", tmp_path / "kdf.json")
    mod = types.SimpleNamespace(KINDS=("mood", "needs"), ModelNotTrained=type("M", (RuntimeError,), {}))
    mod.model_dir = lambda k: tmp_path / {"mood": "mood-1", "needs": "needs-nli"}[k] if k in ("mood", "needs") else None
    mod.analyze = lambda text, only=None: {
        "models": {"mood": "mood-1", "needs": "needs-nli"},
        "sentences": [{"start": 0, "end": len(text), "valence": 3.0}], "entry": {"valence": 3.0, "arousal": 3.0},
        "shift": None, "needs": {"labels": {k: {"score": v, "start": 0, "end": len(text)} for k, v in SCORES.items()},
                                 "default_threshold": 0.9}}
    monkeypatch.setattr(analysis, "_ml", lambda: mod)
    from app.main import app
    c = TestClient(app)
    assert c.post("/api/auth/register", json={"username": "tester", "password": "correct horse 1"}).status_code in (200, 201)
    yield c
    c.post("/api/auth/logout")


def new_entry(c, body="I had to stay late again. My boss decides everything for me."):
    e = c.post("/api/entries", json={"title": "t", "body": body}).json()
    c.patch(f"/api/entries/{e['id']}", json={"status": "done"})
    return e["id"]


def test_api_answers_and_thresholds(client):
    first = new_entry(client)
    assert client.put(f"/api/entries/{first}/needs", json={"label": "autonomy_frustrated", "fits": True}).status_code == 409
    view = client.get(f"/api/entries/{first}/analysis").json()["need_view"]
    assert view["answers"] == {} and view["thresholds"]["autonomy_frustrated"]["threshold"] == 0.9

    assert client.put(f"/api/entries/{first}/needs", json={"label": "autonomy_frustrated", "fits": False}).status_code == 204
    assert client.put(f"/api/entries/{first}/needs", json={"label": "competence_frustrated", "fits": True}).status_code == 204
    assert client.put(f"/api/entries/{first}/needs", json={"label": "nope", "fits": True}).status_code == 422
    view = client.get(f"/api/entries/{first}/analysis").json()["need_view"]
    assert view["answers"] == {"autonomy_frustrated": False, "competence_frustrated": True}
    exported = client.get("/api/export").json()["need_feedback"]
    assert {(r["label"], r["fits"], r["score"], r["model"]) for r in exported} == {
        ("autonomy_frustrated", 0, 0.96, "needs-nli"), ("competence_frustrated", 1, 0.7, "needs-nli")}

    client.put(f"/api/entries/{first}/needs", json={"label": "autonomy_frustrated", "fits": None})
    assert client.get(f"/api/entries/{first}/analysis").json()["need_view"]["answers"] == {"competence_frustrated": True}


def test_api_threshold_fits_after_enough_answers(client):
    # Six entries, same scores: "competence_frustrated" (0.7) fits in three, not in three, ->
    # no split separates them, so the default stays. Then answers on another label that do separate.
    ids = [new_entry(client, f"Entry number {i}. I had to stay late again.") for i in range(6)]
    for i in ids:
        client.get(f"/api/entries/{i}/analysis")
    for k, i in enumerate(ids):
        client.put(f"/api/entries/{i}/needs", json={"label": "competence_frustrated", "fits": k % 2 == 0})
    th = client.get(f"/api/entries/{ids[0]}/analysis").json()["need_view"]["thresholds"]["competence_frustrated"]
    assert th["answers"] == 6 and th["source"] == "yours" and th["threshold"] == 0.9 and th["agrees"] == 0.5


def test_held_entry_has_no_needs(client):
    held = new_entry(client, "I want to kill myself tonight.")
    out = client.get(f"/api/entries/{held}/analysis").json()
    assert out["available"] is False and "need_view" not in out
