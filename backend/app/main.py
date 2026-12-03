import re
from datetime import datetime, timezone
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import analysis, db, feelings, markers, vault, vocabulary

app = FastAPI(title="Write It Out")
# Only answer requests addressed to this computer. Blocks DNS-rebinding attacks,
# where a web page tricks the browser into talking to the local API.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])


@app.exception_handler(vault.Locked)
def _locked(_: Request, __: vault.Locked):
    return JSONResponse({"detail": "The journal is locked"}, status_code=423)


@app.exception_handler(vault.VaultError)
def _vault_error(_: Request, exc: vault.VaultError):
    return JSONResponse({"detail": str(exc)}, status_code=exc.status)


class Credentials(BaseModel):
    username: str
    password: str


class Password(BaseModel):
    password: str


@app.get("/api/auth")
def auth_status():
    return vault.status()


@app.post("/api/auth/register")
def auth_register(data: Credentials):
    vault.register(data.username, data.password)
    db.init()
    return vault.status()


@app.post("/api/auth/claim")
def auth_claim(data: Credentials):
    vault.claim_legacy(data.username, data.password)
    db.init()
    return vault.status()


@app.post("/api/auth/login")
def auth_login(data: Credentials):
    vault.login(data.username, data.password)
    db.init()
    return vault.status()


@app.post("/api/auth/logout")
def auth_logout():
    vault.logout()
    return vault.status()


@app.post("/api/auth/delete-account")
def auth_delete(data: Password):
    vault.delete_account(data.password)
    return vault.status()


Status = Literal["draft", "done"]


class EntryIn(BaseModel):
    title: str = ""
    body: str = ""


class EntryPatch(BaseModel):
    title: str | None = None
    body: str | None = None
    status: Status | None = None


class Entry(BaseModel):
    id: int
    title: str
    body: str
    status: Status
    created_at: str
    updated_at: str
    word_count: int


class EntrySummary(BaseModel):
    id: int
    title: str
    status: Status
    created_at: str
    updated_at: str
    word_count: int
    excerpt: str
    feeling: str | None = None


class Profile(BaseModel):
    first_name: str = ""


class FeelingIn(BaseModel):
    word: str


class Feeling(BaseModel):
    entry_id: int
    word: str
    source: Literal["list", "own"]
    valence: float | None
    arousal: float | None
    created_at: str


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def words(text: str) -> int:
    return len(text.split())


def excerpt(text: str, limit: int = 160) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[:limit].rsplit(" ", 1)[0] + "…"


def to_entry(row) -> Entry:
    return Entry(**dict(row), word_count=words(row["body"]))


def get_row(con, entry_id: int):
    row = con.execute("SELECT * FROM entries WHERE id = ?", (entry_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Entry not found")
    return row


@app.get("/api/entries", response_model=list[EntrySummary])
def list_entries(status: Status | None = None):
    sql, args = "SELECT e.*, f.word AS feeling FROM entries e LEFT JOIN feeling_labels f ON f.entry_id = e.id", ()
    if status:
        sql, args = sql + " WHERE e.status = ?", (status,)
    with db.connect() as con:
        rows = con.execute(sql + " ORDER BY e.created_at DESC, e.id DESC", args).fetchall()
    return [
        EntrySummary(id=r["id"], title=r["title"], status=r["status"], created_at=r["created_at"],
                     updated_at=r["updated_at"], word_count=words(r["body"]), excerpt=excerpt(r["body"]),
                     feeling=r["feeling"])
        for r in rows
    ]


@app.post("/api/entries", response_model=Entry, status_code=201)
def create_entry(data: EntryIn):
    ts = now()
    with db.connect() as con:
        cur = con.execute("INSERT INTO entries (title, body, created_at, updated_at) VALUES (?, ?, ?, ?)",
                          (data.title, data.body, ts, ts))
        return to_entry(get_row(con, cur.lastrowid))


@app.get("/api/entries/{entry_id}", response_model=Entry)
def read_entry(entry_id: int):
    with db.connect() as con:
        return to_entry(get_row(con, entry_id))


@app.patch("/api/entries/{entry_id}", response_model=Entry)
def update_entry(entry_id: int, data: EntryPatch):
    with db.connect() as con:
        row = get_row(con, entry_id)
        title = row["title"] if data.title is None else data.title
        body = row["body"] if data.body is None else data.body
        status = row["status"] if data.status is None else data.status
        if status == "done" and not (body.strip() or title.strip()):
            raise HTTPException(422, "An empty entry can't be finished")
        con.execute("UPDATE entries SET title = ?, body = ?, status = ?, updated_at = ? WHERE id = ?",
                    (title, body, status, now(), entry_id))
        return to_entry(get_row(con, entry_id))


@app.delete("/api/entries/{entry_id}", status_code=204)
def delete_entry(entry_id: int):
    with db.connect() as con:
        get_row(con, entry_id)
        con.execute("DELETE FROM entries WHERE id = ?", (entry_id,))
    return Response(status_code=204)


@app.get("/api/export")
def export_all():
    with db.connect() as con:
        rows = con.execute("SELECT * FROM entries ORDER BY created_at").fetchall()
        labels = {r["entry_id"]: dict(r) for r in con.execute("SELECT * FROM feeling_labels")}
    entries = []
    for r in rows:
        e = dict(r)
        label = labels.get(r["id"])
        e["feeling"] = {k: label[k] for k in ("word", "source", "valence", "arousal", "created_at")} if label else None
        entries.append(e)
    return {"app": "write-it-out", "exported_at": now(), "entries": entries}


@app.delete("/api/entries", status_code=204)
def delete_all(confirm: str = Query(..., description="Must be 'delete'")):
    if confirm != "delete":
        raise HTTPException(400, "Pass confirm=delete to delete every entry")
    with db.connect() as con:
        con.execute("DELETE FROM feeling_labels")
        con.execute("DELETE FROM analyses")
        con.execute("DELETE FROM entries")
    return Response(status_code=204)


# ---------- F2: name the feeling ----------

@app.get("/api/feelings")
def feeling_vocabulary():
    """The word list, with NRC VAD positions when the lexicon is installed."""
    return feelings.vocabulary()


@app.get("/api/feelings/recent", response_model=list[str])
def recent_feelings(limit: int = Query(5, ge=1, le=20)):
    """The writer's own most recently used words, newest first, without repeats."""
    with db.connect() as con:
        rows = con.execute(
            "SELECT word, MAX(created_at) AS last FROM feeling_labels GROUP BY word ORDER BY last DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [r["word"] for r in rows]


@app.get("/api/feelings/vocabulary")
def feeling_vocabulary_stats(tz_offset: int = Query(0, ge=-840, le=840, description="Minutes east of UTC")):
    """F4: your feeling words per month (counts, distinct words, new words, entropy)."""
    with db.connect() as con:
        rows = con.execute(
            "SELECT f.word, e.created_at FROM feeling_labels f JOIN entries e ON e.id = f.entry_id"
        ).fetchall()
    return vocabulary.by_month([(r["word"], r["created_at"]) for r in rows], tz_offset)


@app.get("/api/entries/{entry_id}/feeling", response_model=Feeling | None)
def read_feeling(entry_id: int):
    with db.connect() as con:
        get_row(con, entry_id)
        row = con.execute("SELECT * FROM feeling_labels WHERE entry_id = ?", (entry_id,)).fetchone()
    return Feeling(**dict(row)) if row else None


@app.put("/api/entries/{entry_id}/feeling", response_model=Feeling)
def name_feeling(entry_id: int, data: FeelingIn):
    word = feelings.normalize(data.word)
    source = "list" if word in feelings.WORDS else "own"
    if source == "own" and not feelings.valid_own_word(word):
        raise HTTPException(422, "Use letters only, up to 40 characters")
    pos = feelings.position(word)
    with db.connect() as con:
        if get_row(con, entry_id)["status"] != "done":
            raise HTTPException(409, "Finish the entry before naming the feeling")
        con.execute(
            "INSERT INTO feeling_labels (entry_id, word, source, valence, arousal, created_at) VALUES (?, ?, ?, ?, ?, ?) "
            "ON CONFLICT (entry_id) DO UPDATE SET word = excluded.word, source = excluded.source, "
            "valence = excluded.valence, arousal = excluded.arousal, created_at = excluded.created_at",
            (entry_id, word, source, pos[0] if pos else None, pos[1] if pos else None, now()),
        )
        row = con.execute("SELECT * FROM feeling_labels WHERE entry_id = ?", (entry_id,)).fetchone()
    return Feeling(**dict(row))


@app.delete("/api/entries/{entry_id}/feeling", status_code=204)
def clear_feeling(entry_id: int):
    with db.connect() as con:
        get_row(con, entry_id)
        con.execute("DELETE FROM feeling_labels WHERE entry_id = ?", (entry_id,))
    return Response(status_code=204)



# ---------- F7: language markers ----------

def get_first_name(con) -> str | None:
    row = con.execute("SELECT value FROM profile WHERE key = 'first_name'").fetchone()
    return row["value"] if row and row["value"] else None


@app.get("/api/profile", response_model=Profile)
def read_profile():
    with db.connect() as con:
        return Profile(first_name=get_first_name(con) or "")


@app.put("/api/profile", response_model=Profile)
def update_profile(data: Profile):
    name = data.first_name.strip()
    if name and not re.fullmatch(r"[A-Za-z][A-Za-z'-]{0,39}", name):
        raise HTTPException(422, "Use one word, letters only")
    with db.connect() as con:
        con.execute("INSERT INTO profile (key, value) VALUES ('first_name', ?) "
                    "ON CONFLICT (key) DO UPDATE SET value = excluded.value", (name,))
    return Profile(first_name=name)


@app.get("/api/entries/{entry_id}/markers")
def entry_markers(entry_id: int):
    """Marker counts for one entry, each next to the writer's own 30-day baseline."""
    with db.connect() as con:
        entry = dict(get_row(con, entry_id))
        history = [dict(r) for r in con.execute(
            "SELECT id, body, created_at FROM entries WHERE status = 'done' AND id != ?", (entry_id,))]
        name = get_first_name(con)
    return markers.describe(entry, history, name)


# ---------- F3/F5: model analysis ----------

@app.get("/api/entries/{entry_id}/analysis")
def entry_analysis(entry_id: int):
    """Mood (and emotions, once trained) per sentence. `available: false` with a reason when the
    models aren't installed or trained; the app shows the reason instead of made-up numbers."""
    with db.connect() as con:
        body = get_row(con, entry_id)["body"]
        try:
            return {"available": True, **analysis.get(con, entry_id, body), "about": analysis.about()}
        except analysis.Unavailable as e:
            return {"available": False, "reason": str(e)}


# ---------- Timeline: mood per finished entry ----------

@app.get("/api/timeline")
def timeline():
    """Every finished entry, oldest first, with its cached mood and the feeling the writer named.

    Only cached analyses are returned, so this is fast. `missing` lists the entries that still
    need analysing; the app requests /api/entries/{id}/analysis for each and fills them in."""
    with db.connect() as con:
        rows = con.execute(
            "SELECT e.id, e.title, e.body, e.created_at, f.word, f.valence AS f_valence, f.arousal AS f_arousal "
            "FROM entries e LEFT JOIN feeling_labels f ON f.entry_id = e.id "
            "WHERE e.status = 'done' ORDER BY e.created_at").fetchall()
        try:
            models = analysis.current_models()
            available, reason = True, None
        except analysis.Unavailable as e:
            models, available, reason = None, False, str(e)
        points, missing = [], []
        for r in rows:
            mood = None
            if available and models.get("mood") and r["body"].strip():
                hit = analysis.cached(con, r["id"], r["body"], models)
                if hit is None:
                    missing.append(r["id"])
                elif hit.get("entry"):
                    mood = {"valence": hit["entry"]["valence"],
                            "sentences": sum(1 for s in hit["sentences"] if "valence" in s)}
            points.append({
                "id": r["id"], "title": r["title"], "created_at": r["created_at"], "words": words(r["body"]),
                "feeling": {"word": r["word"], "valence": r["f_valence"], "arousal": r["f_arousal"]} if r["word"] else None,
                "mood": mood,
            })
    return {"available": available, "reason": reason, "models": models, "entries": points, "missing": missing}
