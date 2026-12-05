import json
import re
from datetime import date, datetime, timedelta, timezone
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import analysis, db, emotions, feelings, topic_eval, loops, markers, needs, people, personal, safety, vault, vocabulary, weekly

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
        corrections = [dict(r) for r in con.execute("SELECT key, merged_into, hidden FROM people")]
        topic_fixes = [dict(r) for r in con.execute("SELECT entry_id, topic, present FROM topic_overrides")]
        pattern_fixes = [dict(r) for r in con.execute("SELECT entry_id, pattern, start_char, end_char FROM pattern_dismissals")]
        loop_fixes = [r["entry_id"] for r in con.execute("SELECT entry_id FROM loop_dismissals")]
        need_answers = [dict(r) for r in con.execute("SELECT entry_id, label, fits, score, model FROM need_feedback")]
        topic_labels = [{**dict(r), "topics": json.loads(r["topics"])} for r in con.execute(
            "SELECT entry_id, topics, labelled_at FROM topic_labels")]
    entries = []
    for r in rows:
        e = dict(r)
        label = labels.get(r["id"])
        e["feeling"] = {k: label[k] for k in ("word", "source", "valence", "arousal", "created_at")} if label else None
        entries.append(e)
    return {"app": "write-it-out", "exported_at": now(), "entries": entries, "people_corrections": corrections,
            "topic_corrections": topic_fixes, "pattern_dismissals": pattern_fixes,
            "loop_dismissals": loop_fixes,
            "need_feedback": need_answers, "topic_labels": topic_labels}


@app.delete("/api/entries", status_code=204)
def delete_all(confirm: str = Query(..., description="Must be 'delete'")):
    if confirm != "delete":
        raise HTTPException(400, "Pass confirm=delete to delete every entry")
    with db.connect() as con:
        con.execute("DELETE FROM feeling_labels")
        con.execute("DELETE FROM analyses")
        con.execute("DELETE FROM mentions")
        con.execute("DELETE FROM people_scans")
        con.execute("DELETE FROM people")
        con.execute("DELETE FROM topic_overrides")
        con.execute("DELETE FROM safety_overrides")
        con.execute("DELETE FROM pattern_dismissals")
        con.execute("DELETE FROM loop_dismissals")
        con.execute("DELETE FROM need_feedback")
        con.execute("DELETE FROM topic_labels")
        con.execute("DELETE FROM entries")
    return Response(status_code=204)


# ---------- F2: name the feeling ----------

@app.get("/api/feelings")
def feeling_vocabulary():
    """The word list: the How We Feel grid (cell and position per word), or the fallback list with
    NRC VAD positions when the grid file is missing."""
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
    return Feeling(**{**dict(row), **_current_position(row)}) if row else None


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
    return Feeling(**{**dict(row), **_current_position(row)})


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
        if safety_state(con, entry_id, entry["body"])["held"]:
            raise HTTPException(409, "This entry isn't analysed because it may be about hurting yourself.")
        held = held_ids(con)
        history = [dict(r) for r in con.execute(
            "SELECT id, body, created_at FROM entries WHERE status = 'done' AND id != ?", (entry_id,))
            if r["id"] not in held]
        name = get_first_name(con)
    return markers.describe(entry, history, name)


# ---------- F13: safety ----------

def safety_state(con, entry_id: int, body: str) -> dict:
    """flagged: the safety rules matched; held: flagged and the writer hasn't chosen to analyse it."""
    if not safety.flagged(body):
        return {"flagged": False, "held": False}
    row = con.execute("SELECT text_hash FROM safety_overrides WHERE entry_id = ?", (entry_id,)).fetchone()
    overridden = row is not None and row["text_hash"] == analysis.text_hash(body)
    return {"flagged": True, "held": not overridden}


def held_ids(con) -> set[int]:
    """Entries whose analysis is held back by the safety check (any status)."""
    over = {r["entry_id"]: r["text_hash"] for r in con.execute("SELECT entry_id, text_hash FROM safety_overrides")}
    return {r["id"] for r in con.execute("SELECT id, body FROM entries")
            if safety.flagged(r["body"]) and over.get(r["id"]) != analysis.text_hash(r["body"])}


class SafetyChoice(BaseModel):
    analyse: bool


@app.get("/api/entries/{entry_id}/safety")
def entry_safety(entry_id: int):
    with db.connect() as con:
        return safety_state(con, entry_id, get_row(con, entry_id)["body"])


@app.put("/api/entries/{entry_id}/safety")
def set_entry_safety(entry_id: int, data: SafetyChoice):
    """The writer's choice for a flagged entry: analyse it anyway, or hold it back again."""
    with db.connect() as con:
        body = get_row(con, entry_id)["body"]
        if data.analyse:
            con.execute("INSERT INTO safety_overrides (entry_id, text_hash) VALUES (?, ?) "
                        "ON CONFLICT (entry_id) DO UPDATE SET text_hash = excluded.text_hash",
                        (entry_id, analysis.text_hash(body)))
        else:
            con.execute("DELETE FROM safety_overrides WHERE entry_id = ?", (entry_id,))
        return safety_state(con, entry_id, body)


# ---------- F3/F5: model analysis ----------

@app.get("/api/entries/{entry_id}/analysis")
def entry_analysis(entry_id: int, parts: str | None = None):
    """Mood, emotions, topics, patterns and needs. `available: false` with a reason when the
    models aren't installed or trained; the app shows the reason instead of made-up numbers.

    parts: comma-separated kinds to make sure of (default: all). Only those are computed if
    missing; others already cached come back too, the rest are listed in `pending`."""
    try:
        wanted = analysis.parse_parts(parts)
    except ValueError as e:
        raise HTTPException(422, str(e))
    with db.connect() as con:
        body = get_row(con, entry_id)["body"]
        state = safety_state(con, entry_id, body)
        if state["held"]:
            return {"available": False, "safety": True,
                    "reason": "This entry isn't analysed because it may be about hurting yourself."}
        try:
            result = analysis.get(con, entry_id, body, wanted)
            fixes = {r["topic"]: bool(r["present"]) for r in con.execute(
                "SELECT topic, present FROM topic_overrides WHERE entry_id = ?", (entry_id,))}
            dismissed = [{"pattern": r["pattern"], "start": r["start_char"], "end": r["end_char"]} for r in con.execute(
                "SELECT pattern, start_char, end_char FROM pattern_dismissals WHERE entry_id = ?", (entry_id,))]
            return {"available": True, **result, "topic_overrides": fixes, "pattern_dismissed": dismissed,
                    "need_view": need_view(con, entry_id, result),
                    "feeling_hints": emotions.hints(result, emotions.model_meta()
                                                     if (result.get("models") or {}).get("emotions") else None),
                    "about": analysis.about(),
                    "personal": personal_reading(con, entry_id, result), "safety_overridden": state["flagged"]}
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
        held = held_ids(con)
        for r in rows:
            mood = None
            if available and models.get("mood") and r["body"].strip() and r["id"] not in held:
                hit = analysis.cached(con, r["id"], r["body"], models, ("mood",))
                if hit is None:
                    missing.append(r["id"])
                elif hit.get("entry"):
                    mood = {"valence": hit["entry"]["valence"],
                            "sentences": sum(1 for s in hit["sentences"] if "valence" in s)}
            points.append({
                "id": r["id"], "title": r["title"], "created_at": r["created_at"], "words": words(r["body"]),
                "feeling": _feeling_point(r["word"], r["f_valence"], r["f_arousal"]) if r["word"] else None,
                "mood": mood,
            })
    return {"available": available, "reason": reason, "models": models, "entries": points, "missing": missing}


# ---------- F8: people ----------

class PersonMerge(BaseModel):
    key: str
    into: str


class PersonKey(BaseModel):
    key: str


class PersonHidden(BaseModel):
    key: str
    hidden: bool


def scan_people(con) -> None:
    """Find names in finished entries that haven't been scanned with this text and model."""
    rows = con.execute(
        "SELECT e.id, e.body, s.text_hash, s.model FROM entries e "
        "LEFT JOIN people_scans s ON s.entry_id = e.id WHERE e.status = 'done'").fetchall()
    held = held_ids(con)
    for r in rows:
        h = analysis.text_hash(r["body"])
        if r["id"] in held:  # no names from held entries; rescanned once the writer allows it
            con.execute("DELETE FROM mentions WHERE entry_id = ?", (r["id"],))
            con.execute("DELETE FROM people_scans WHERE entry_id = ?", (r["id"],))
            continue
        if r["text_hash"] == h and r["model"] == people.MODEL:
            continue
        found = people.extract(r["body"])
        con.execute("DELETE FROM mentions WHERE entry_id = ?", (r["id"],))
        con.executemany("INSERT INTO mentions (entry_id, key, surface, start_char, end_char) VALUES (?, ?, ?, ?, ?)",
                        [(r["id"], *m) for m in found])
        con.execute("INSERT INTO people_scans (entry_id, text_hash, model) VALUES (?, ?, ?) "
                    "ON CONFLICT (entry_id) DO UPDATE SET text_hash = excluded.text_hash, model = excluded.model",
                    (r["id"], h, people.MODEL))


def corrections(con) -> tuple[dict[str, str], set[str]]:
    merged = {r["key"]: r["merged_into"] for r in con.execute("SELECT key, merged_into FROM people WHERE merged_into IS NOT NULL")}
    hidden = {r["key"] for r in con.execute("SELECT key FROM people WHERE hidden = 1")}
    return merged, hidden


def canonical(k: str, merged: dict[str, str]) -> str:
    seen = set()
    while k in merged and k not in seen:
        seen.add(k)
        k = merged[k]
    return k


def cached_analyses(con) -> dict:
    """Mood and topics of every finished entry, from cached analyses only. `missing` lists the
    entries whose analysis is absent or stale; pages request those one by one and reload."""
    out = {"valence": {}, "topics": {}, "missing": [], "reason": None, "models": {}}
    try:
        models = analysis.current_models()
    except analysis.Unavailable as e:
        out["reason"] = str(e)
        return out
    out["models"] = models
    overrides: dict[int, dict[str, bool]] = {}
    for r in con.execute("SELECT entry_id, topic, present FROM topic_overrides"):
        overrides.setdefault(r["entry_id"], {})[r["topic"]] = bool(r["present"])
    held = held_ids(con)
    for r in con.execute("SELECT id, body FROM entries WHERE status = 'done'"):
        if not r["body"].strip() or r["id"] in held:
            continue
        hit = analysis.cached(con, r["id"], r["body"], models, ("mood", "topics"))
        if hit is None:
            out["missing"].append(r["id"])
            continue
        if hit.get("entry"):
            out["valence"][r["id"]] = hit["entry"]["valence"]
        if hit.get("topics") is not None:
            out["topics"][r["id"]] = analysis.final_topics(hit["topics"], overrides.get(r["id"], {}))
    return out


@app.get("/api/people")
def list_people():
    with db.connect() as con:
        try:
            scan_people(con)
        except people.Unavailable as e:
            return {"available": False, "reason": str(e)}
        merged, hidden = corrections(con)
        rows = con.execute(
            "SELECT m.entry_id, m.key, m.surface, e.title, e.body, e.created_at FROM mentions m "
            "JOIN entries e ON e.id = m.entry_id WHERE e.status = 'done' ORDER BY e.created_at").fetchall()
        held = held_ids(con)
        done = [dict(r) for r in con.execute("SELECT id, title, body, created_at FROM entries WHERE status = 'done'")
                if r["id"] not in held]

        # Mood per entry, from cached analyses only (the page asks for the missing ones).
        cached_all = cached_analyses(con)
        valence, missing, mood_reason = cached_all["valence"], cached_all["missing"], cached_all["reason"]
        if mood_reason is None and not cached_all["models"].get("mood"):
            mood_reason = "No mood model has been trained yet."

    groups: dict[str, dict] = {}
    for r in rows:
        c = canonical(r["key"], merged)
        g = groups.setdefault(c, {"entries": {}, "surfaces": {}, "keys": set()})
        g["entries"][r["entry_id"]] = {"id": r["entry_id"], "title": r["title"], "created_at": r["created_at"]}
        g["surfaces"][r["surface"]] = g["surfaces"].get(r["surface"], 0) + 1
        g["keys"].add(r["key"])

    # NER misses some mentions of a name it found elsewhere ("Ana cooked dinner"). Once a name
    # is known, its capitalised spellings count in every finished entry.
    for c, g in groups.items():
        if c in hidden:
            continue
        pattern = people.name_pattern([s for s in g["surfaces"] if s[:1].isupper() and people.key(s) not in people.KIN])
        if pattern is None:
            continue
        for e in done:
            if e["id"] not in g["entries"] and pattern.search(e["body"]):
                g["entries"][e["id"]] = {"id": e["id"], "title": e["title"], "created_at": e["created_at"]}

    def name(g):  # the spelling used most often
        return max(g["surfaces"].items(), key=lambda kv: (kv[1], kv[0][:1].isupper()))[0]

    shown = {k: g for k, g in groups.items() if k not in hidden}
    stats = people.compare({k: set(g["entries"]) for k, g in shown.items()}, valence) if valence else {}
    out = []
    for k, g in shown.items():
        entries = sorted(g["entries"].values(), key=lambda e: e["created_at"], reverse=True)
        out.append({
            "key": k, "name": name(g), "spellings": sorted(g["surfaces"]),
            "merged": sorted(x for x in g["keys"] if x != k),
            "entries": entries, "count": len(entries), "last": entries[0]["created_at"],
            "mood": stats.get(k),
        })
    out.sort(key=lambda p: (-p["count"], p["name"].lower()))
    return {
        "available": True, "model": people.MODEL, "min_n": people.MIN_N,
        "mood_available": mood_reason is None, "mood_reason": mood_reason,
        "analysed": len(valence), "missing": missing,
        "people": out,
        "hidden": sorted(({"key": k, "name": name(g)} for k, g in groups.items() if k in hidden), key=lambda p: p["name"].lower()),
    }


def _set_person(con, key: str, **cols) -> None:
    con.execute("INSERT INTO people (key) VALUES (?) ON CONFLICT (key) DO NOTHING", (key,))
    for col, val in cols.items():
        con.execute(f"UPDATE people SET {col} = ? WHERE key = ?", (val, key))


@app.post("/api/people/merge", status_code=204)
def merge_person(data: PersonMerge):
    """'Same person as': every mention of `key` counts as `into` from now on."""
    with db.connect() as con:
        merged, _ = corrections(con)
        into = canonical(people.key(data.into), merged)
        k = people.key(data.key)
        if not k or not into or canonical(into, merged) == k or into == k:
            raise HTTPException(422, "Can't merge a person into themselves")
        _set_person(con, k, merged_into=into)
    return Response(status_code=204)


@app.post("/api/people/unmerge", status_code=204)
def unmerge_person(data: PersonKey):
    with db.connect() as con:
        _set_person(con, people.key(data.key), merged_into=None)
    return Response(status_code=204)


@app.post("/api/people/hidden", status_code=204)
def hide_person(data: PersonHidden):
    """'Not a person' (or undo it)."""
    with db.connect() as con:
        _set_person(con, people.key(data.key), hidden=1 if data.hidden else 0)
    return Response(status_code=204)


# ---------- F8: topics ----------

# Lemotif's topics (writeitout_ml.data.TOPICS), repeated here so corrections can be checked
# without importing the ML package.
TOPICS = ("exercise", "family", "food", "friends", "god", "health", "love", "recreation", "school", "sleep", "work")


class TopicFix(BaseModel):
    topic: str
    present: bool | None  # None removes the correction


@app.put("/api/entries/{entry_id}/topics", status_code=204)
def fix_topic(entry_id: int, data: TopicFix):
    """Add a topic the model missed, remove one it got wrong, or undo either."""
    if data.topic not in TOPICS:
        raise HTTPException(422, f"Unknown topic. Use one of: {', '.join(TOPICS)}")
    with db.connect() as con:
        get_row(con, entry_id)
        if data.present is None:
            con.execute("DELETE FROM topic_overrides WHERE entry_id = ? AND topic = ?", (entry_id, data.topic))
        else:
            con.execute("INSERT INTO topic_overrides (entry_id, topic, present) VALUES (?, ?, ?) "
                        "ON CONFLICT (entry_id, topic) DO UPDATE SET present = excluded.present",
                        (entry_id, data.topic, int(data.present)))
    return Response(status_code=204)


@app.get("/api/topics")
def list_topics():
    """Each topic's finished entries (model topics + corrections) and the same mood comparison
    as for people: entries on the topic vs. all other analysed entries."""
    with db.connect() as con:
        c = cached_analyses(con)
        done = {r["id"]: dict(r) for r in con.execute(
            "SELECT id, title, created_at FROM entries WHERE status = 'done'")}
    if c["reason"]:
        return {"available": False, "reason": c["reason"]}
    if not c["models"].get("topics"):
        return {"available": False, "reason": "No topic model has been trained yet. See ml/README.md."}
    groups: dict[str, set[int]] = {}
    for eid, ts in c["topics"].items():
        for t in ts:
            groups.setdefault(t, set()).add(eid)
    stats = people.compare(groups, c["valence"]) if c["valence"] else {}
    out = []
    for t, ids in groups.items():
        entries = sorted((done[i] for i in ids if i in done), key=lambda e: e["created_at"], reverse=True)
        out.append({"topic": t, "count": len(entries), "last": entries[0]["created_at"] if entries else None,
                    "entries": entries, "mood": stats.get(t)})
    out.sort(key=lambda x: (-x["count"], x["topic"]))
    return {"available": True, "model": c["models"]["topics"], "min_n": people.MIN_N,
            "mood_available": bool(c["valence"]) or bool(c["models"].get("mood")),
            "analysed": len(c["topics"]), "missing": c["missing"], "topics": out}


# ---------- F12: weekly reflection ----------

@app.get("/api/week")
def week_reflection(start: str | None = Query(None, description="Any day of the week, YYYY-MM-DD; default: this week"),
                    tz_offset: int = Query(0, ge=-840, le=840, description="Minutes east of UTC")):
    """One week (Monday to Sunday, local time) next to the 4 weeks before it: writing, mood,
    named feelings, topics, people, word markers and one prompt. Mood uses cached analyses only;
    `missing` lists entries in the 5 weeks that the page should analyse first."""
    tz = timezone(timedelta(minutes=tz_offset))
    try:
        day = date.fromisoformat(start) if start else datetime.now(tz).date()
    except ValueError:
        raise HTTPException(422, "start must be a date like 2026-12-03")
    first = weekly.week_start(day)
    base_start, week_start, week_end = weekly.bounds(first, tz_offset)
    at = lambda iso: datetime.fromisoformat(iso)  # noqa: E731

    with db.connect() as con:
        held = held_ids(con)
        done = [dict(r) for r in con.execute(
            "SELECT id, title, body, created_at FROM entries WHERE status = 'done' ORDER BY created_at")]
        labels = [dict(r) for r in con.execute(
            "SELECT f.word, e.created_at FROM feeling_labels f JOIN entries e ON e.id = f.entry_id "
            "WHERE e.status = 'done'")]
        cached = cached_analyses(con)
        name = get_first_name(con)

    this = [e for e in done if week_start <= at(e["created_at"]) < week_end]
    before = [e for e in done if base_start <= at(e["created_at"]) < week_start]
    this_ids, before_ids = {e["id"] for e in this}, {e["id"] for e in before}
    summary = lambda e: {"id": e["id"], "title": e["title"], "created_at": e["created_at"]}  # noqa: E731

    writing = {
        "entries": len(this),
        "words": sum(words(e["body"]) for e in this),
        "days": len({at(e["created_at"]).astimezone(tz).date() for e in this}),
        "baseline_entries": len(before),
    }

    val = cached["valence"]
    mood_reason = cached["reason"] or (None if cached["models"].get("mood") else "No mood model has been trained yet.")
    mood = weekly.mood([val[i] for i in this_ids if i in val], [val[i] for i in before_ids if i in val])
    mood["available"], mood["reason"] = mood_reason is None, mood_reason
    read_this = [e for e in this if e["id"] in val]
    lowest = min(read_this, key=lambda e: val[e["id"]], default=None)

    # Feeling words named this week; "new" means never named before this week.
    earlier = {l["word"] for l in labels if at(l["created_at"]) < week_start}
    counts: dict[str, int] = {}
    for l in labels:
        if week_start <= at(l["created_at"]) < week_end:
            counts[l["word"]] = counts.get(l["word"], 0) + 1
    feelings_out = [{"word": w, "count": c, "new": w not in earlier}
                    for w, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]

    def grouped(groups: dict[str, set[int]], key: str) -> list[dict]:
        out = []
        for k, ids in groups.items():
            n = len(ids & this_ids)
            if n:
                out.append({key: k, "count": n, "new": not (ids & before_ids)})
        return sorted(out, key=lambda x: (-x["count"], x[key]))

    topics_out = None
    if cached["models"].get("topics"):
        by_topic: dict[str, set[int]] = {}
        for eid, ts in cached["topics"].items():
            for t in ts:
                by_topic.setdefault(t, set()).add(eid)
        topics_out = grouped(by_topic, "topic")

    people_out, people_reason = None, None
    p = list_people()
    if p["available"]:
        people_out = [x | {"name": next(q["name"] for q in p["people"] if q["key"] == x["key"])}
                      for x in grouped({q["key"]: {e["id"] for e in q["entries"]} for q in p["people"]}, "key")]
    else:
        people_reason = p["reason"]

    # Held entries are counted as writing but never analysed (no words, mood, prompt target).
    words_out = weekly.word_markers([e for e in this if e["id"] not in held],
                                    [e for e in done if e["id"] not in held], week_start, name)
    window = this_ids | before_ids
    first_entry = at(done[0]["created_at"]).astimezone(tz).date() if done else None
    return {
        "start": first.isoformat(), "end": (first + timedelta(days=6)).isoformat(),
        "baseline_weeks": weekly.BASELINE_WEEKS,
        "earliest": weekly.week_start(first_entry).isoformat() if first_entry else None,
        "current": weekly.week_start(datetime.now(tz).date()).isoformat(),
        "entries": [summary(e) for e in reversed(this)],
        "writing": writing, "mood": mood,
        "lowest": summary(lowest) if lowest and mood["comparison"] == "less pleasant" else None,
        "feelings": feelings_out,
        "topics": topics_out, "topics_reason": None if topics_out is not None else (cached["reason"] or "No topic model has been trained yet."),
        "people": people_out, "people_reason": people_reason,
        "markers": words_out,
        "prompt": weekly.prompt(mood, words_out, topics_out or [], summary(lowest) if lowest else None, name),
        "missing": [i for i in cached["missing"] if i in window],
    }


def _current_position(row) -> dict:
    """valence/arousal of a saved feeling label from the current word list, when the word has one."""
    pos = feelings.position(row["word"])
    return {"valence": pos[0], "arousal": pos[1]} if pos else {}


def _feeling_point(word: str, valence, arousal) -> dict:
    """A named feeling with its current position (grid, else lexicon); the numbers saved with the
    label are only used when the word has no position now."""
    pos = feelings.position(word)
    return {"word": word, "valence": pos[0] if pos else valence, "arousal": pos[1] if pos else arousal}


# ---------- F11: personalization ----------

def personal_items(con) -> dict:
    """Finished entries with a named feeling that has a position (grid or lexicon), joined with their cached
    mood analysis. `missing` lists labelled entries whose analysis isn't cached yet."""
    out = {"items": [], "missing": [], "labels": 0, "no_number": 0, "reason": None}
    rows = con.execute(
        "SELECT e.id, e.body, e.created_at, f.word, f.valence FROM entries e JOIN feeling_labels f ON f.entry_id = e.id "
        "WHERE e.status = 'done' ORDER BY e.created_at").fetchall()
    # The position is looked up now, not taken from when the word was saved, so every label uses the
    # current word list (grid) and older labels saved with NRC numbers don't mix scales.
    rows = [{**dict(r), "valence": (feelings.position(r["word"]) or (None,))[0]} for r in rows]
    out["labels"] = len(rows)
    try:
        models = analysis.current_models()
    except analysis.Unavailable as e:
        out["reason"] = str(e)
        return out
    if not models.get("mood"):
        out["reason"] = "No mood model has been trained yet."
        return out
    held = held_ids(con)
    for r in rows:
        if r["valence"] is None:
            out["no_number"] += 1
            continue
        if not r["body"].strip() or r["id"] in held:
            continue
        hit = analysis.cached(con, r["id"], r["body"], models, ("mood",))
        if hit is None:
            out["missing"].append(r["id"])
            continue
        x = personal.features(hit)
        if x is not None:
            out["items"].append({"id": r["id"], "created_at": r["created_at"], "y": r["valence"], "x": x})
    return out


def personal_reading(con, entry_id: int, result: dict) -> dict | None:
    """The personal model's reading of one entry, only once the model has earned it
    (personal.usable). Fitted on every other labelled entry, so an entry's own label never
    feeds its own reading."""
    x = personal.features(result)
    if x is None:
        return None
    got = personal_items(con)
    if got["reason"] or not personal.usable(personal.evaluate(got["items"])["summary"]):
        return None
    others = [i for i in got["items"] if i["id"] != entry_id]
    v = personal.Ridge([i["x"] for i in others], [i["y"] for i in others]).predict(x)
    return {"valence": round(v, 3), "reads": personal.reads(v), "base": round(personal.base(x), 3),
            "labels": len(others)}


@app.get("/api/personal")
def personal_model():
    """F11: the prequential comparison of the mood model alone, your average label and the
    personal model, and whether the app uses the personal model yet."""
    with db.connect() as con:
        got = personal_items(con)
    ev = personal.evaluate(got["items"]) if not got["reason"] else {"steps": [], "curve": [], "summary": None}
    fitted = personal.Ridge([i["x"] for i in got["items"]], [i["y"] for i in got["items"]]) \
        if len(got["items"]) >= personal.MIN_FIT else None
    return {
        "available": got["reason"] is None, "reason": got["reason"],
        "labels": got["labels"], "no_number": got["no_number"], "usable_labels": len(got["items"]),
        "missing": got["missing"],
        "min_fit": personal.MIN_FIT, "min_use": personal.MIN_USE, "alpha": personal.ALPHA,
        "features": list(personal.FEATURES),
        "coef": None if fitted is None else {k: round(c, 3) for k, c in zip(personal.FEATURES, fitted.coef)},
        "intercept": None if fitted is None else round(fitted.intercept, 3),
        **ev, "used": personal.usable(ev["summary"]),
    }


# ---------- F6: thinking patterns (experimental) ----------

PATTERNS = ("all_or_nothing", "overgeneralization", "mental_filter", "should", "labeling",
            "personalization", "magnification", "emotional_reasoning", "mind_reading", "fortune_telling")


class PatternFix(BaseModel):
    pattern: str
    start: int
    end: int
    dismissed: bool


@app.put("/api/entries/{entry_id}/patterns", status_code=204)
def fix_pattern(entry_id: int, data: PatternFix):
    """'Doesn't fit' for one pattern on one sentence, or undo it. Kept as data for later evaluation."""
    if data.pattern not in PATTERNS:
        raise HTTPException(422, "Unknown pattern")
    with db.connect() as con:
        get_row(con, entry_id)
        if data.dismissed:
            con.execute("INSERT OR IGNORE INTO pattern_dismissals (entry_id, pattern, start_char, end_char) "
                        "VALUES (?, ?, ?, ?)", (entry_id, data.pattern, data.start, data.end))
        else:
            con.execute("DELETE FROM pattern_dismissals WHERE entry_id = ? AND pattern = ? AND start_char = ? "
                        "AND end_char = ?", (entry_id, data.pattern, data.start, data.end))
    return Response(status_code=204)


# ---------- F9: stuck loops (experimental) ----------

def loop_entries(con) -> tuple[list[dict], dict]:
    """Finished, not-held entries with their cached valence (None if not analysed yet)."""
    c = cached_analyses(con)
    held = held_ids(con)
    rows = [dict(r) for r in con.execute(
        "SELECT id, title, body, created_at FROM entries WHERE status = 'done' ORDER BY created_at")]
    return [r | {"valence": c["valence"].get(r["id"])} for r in rows if r["id"] not in held], c


@app.get("/api/loops")
def stuck_loops(entry_id: int | None = Query(None, description="Only the loop ending at this entry")):
    """Current loops (newest entry in the last week), or the one ending at `entry_id`.
    A heuristic with chosen settings, returned with the response; see app/loops.py."""
    with db.connect() as con:
        if entry_id is not None:
            get_row(con, entry_id)
        entries, c = loop_entries(con)
        excluded = {r["entry_id"] for r in con.execute("SELECT entry_id FROM loop_dismissals")}
    if c["reason"]:
        return {"available": False, "reason": c["reason"]}
    if not c["models"].get("mood"):
        return {"available": False, "reason": "Loops need the mood model, which hasn't been trained yet."}
    out = loops.find(entries, datetime.now(timezone.utc), anchor=entry_id, excluded=excluded)
    return {"available": True, **out, "dismissed": sorted(excluded), "missing": c["missing"]}


class LoopFix(BaseModel):
    entries: list[int]
    dismissed: bool


@app.put("/api/loops", status_code=204)
def fix_loop(data: LoopFix):
    """'Not a loop': these entries never join a loop again. Undo with dismissed = false."""
    with db.connect() as con:
        for i in data.entries:
            get_row(con, i)
        if data.dismissed:
            con.executemany("INSERT OR IGNORE INTO loop_dismissals (entry_id) VALUES (?)", [(i,) for i in data.entries])
        else:
            con.executemany("DELETE FROM loop_dismissals WHERE entry_id = ?", [(i,) for i in data.entries])
    return Response(status_code=204)


# ---------- F10: needs (experimental) ----------

def need_view(con, entry_id: int, result: dict) -> dict | None:
    """Per label: the threshold now in use (default or fitted on the writer's answers) and this
    entry's answer, if any. Which needs to show is score >= threshold; the page applies it."""
    found = result.get("needs")
    model = (result.get("models") or {}).get("needs")
    if not found or not model:
        return None
    rows = [dict(r) for r in con.execute("SELECT label, score, fits FROM need_feedback WHERE model = ?", (model,))]
    mine = {r["label"]: bool(r["fits"]) for r in con.execute(
        "SELECT label, fits FROM need_feedback WHERE entry_id = ? AND model = ?", (entry_id, model))}
    return {"thresholds": needs.thresholds(rows, float(found.get("default_threshold", 0.9))), "answers": mine,
            "min_answers": needs.MIN_ANSWERS, "min_each": needs.MIN_EACH}


class NeedAnswer(BaseModel):
    label: str
    fits: bool | None  # None removes the answer


@app.put("/api/entries/{entry_id}/needs", status_code=204)
def answer_need(entry_id: int, data: NeedAnswer):
    """Record whether a need fits this entry, with the score the current model gave it."""
    if data.label not in needs.LABELS:
        raise HTTPException(422, "unknown need")
    with db.connect() as con:
        body = get_row(con, entry_id)["body"]
        if data.fits is None:
            con.execute("DELETE FROM need_feedback WHERE entry_id = ? AND label = ?", (entry_id, data.label))
            return Response(status_code=204)
        try:
            hit = analysis.cached(con, entry_id, body, analysis.current_models(), ("needs",))
        except analysis.Unavailable as e:
            raise HTTPException(409, str(e))
        if not hit or not hit.get("needs") or data.label not in hit["needs"]["labels"]:
            raise HTTPException(409, "Analyse this entry first.")
        con.execute(
            "INSERT INTO need_feedback (entry_id, label, fits, score, model) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT (entry_id, label) DO UPDATE SET fits = excluded.fits, score = excluded.score, "
            "model = excluded.model",
            (entry_id, data.label, int(data.fits), hit["needs"]["labels"][data.label]["score"], hit["models"]["needs"]))
    return Response(status_code=204)


# ---------- F8 check: label topics on your own entries ----------

class TopicLabel(BaseModel):
    topics: list[str]


def _labelable(con) -> list:
    """Finished, non-empty entries that aren't held by the safety check, in the fixed shuffle order."""
    held = held_ids(con)
    rows = [r for r in con.execute("SELECT id, title, body, created_at FROM entries WHERE status = 'done'")
            if r["body"].strip() and r["id"] not in held]
    return sorted(rows, key=lambda r: topic_eval.order_key(r["id"]))


def _labels(con) -> dict[int, dict]:
    return {r["entry_id"]: {"topics": json.loads(r["topics"]), "text_hash": r["text_hash"]}
            for r in con.execute("SELECT entry_id, topics, text_hash FROM topic_labels")}


@app.get("/api/topic-labels")
def topic_labels_state():
    """Progress and the entries still to label, in a fixed shuffled order. The page shows each
    entry without the model's topics, on purpose."""
    with db.connect() as con:
        rows = _labelable(con)
        labels = _labels(con)
    current = {r["id"] for r in rows if r["id"] in labels and labels[r["id"]]["text_hash"] == analysis.text_hash(r["body"])}
    stale = [r["id"] for r in rows if r["id"] in labels and r["id"] not in current]
    return {"total": len(rows), "labelled": len(current), "stale": stale,
            "queue": [r["id"] for r in rows if r["id"] not in current],
            "topics": list(topic_eval.TOPICS)}


@app.put("/api/topic-labels/{entry_id}", status_code=204)
def set_topic_label(entry_id: int, data: TopicLabel):
    bad = [t for t in data.topics if t not in topic_eval.TOPICS]
    if bad:
        raise HTTPException(422, f"unknown topic(s): {', '.join(bad)}")
    with db.connect() as con:
        body = get_row(con, entry_id)["body"]
        topics = [t for t in topic_eval.TOPICS if t in set(data.topics)]
        con.execute(
            "INSERT INTO topic_labels (entry_id, topics, text_hash, labelled_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT (entry_id) DO UPDATE SET topics = excluded.topics, text_hash = excluded.text_hash, "
            "labelled_at = excluded.labelled_at",
            (entry_id, json.dumps(topics), analysis.text_hash(body), now()))
    return Response(status_code=204)


@app.delete("/api/topic-labels/{entry_id}", status_code=204)
def delete_topic_label(entry_id: int):
    with db.connect() as con:
        con.execute("DELETE FROM topic_labels WHERE entry_id = ?", (entry_id,))
    return Response(status_code=204)


@app.get("/api/topic-labels/evaluation")
def topic_labels_evaluation():
    """The topic model's entry topics (before your corrections) against your labels. `missing`
    lists labelled entries without an up-to-date topics analysis; the page asks for those."""
    with db.connect() as con:
        rows = {r["id"]: r for r in _labelable(con)}
        labels = _labels(con)
        try:
            models = analysis.current_models()
        except analysis.Unavailable as e:
            return {"available": False, "reason": str(e)}
        if not models.get("topics"):
            return {"available": False, "reason": "No topic model has been trained yet."}
        preds, gold, missing, ids = [], [], [], []
        for eid, lab in labels.items():
            r = rows.get(eid)
            if r is None or lab["text_hash"] != analysis.text_hash(r["body"]):
                continue
            hit = analysis.cached(con, eid, r["body"], models, ("topics",))
            if hit is None or hit.get("topics") is None:
                missing.append(eid)
                continue
            preds.append({t["topic"] for t in hit["topics"]})
            gold.append(set(lab["topics"]))
            ids.append(eid)
    result = topic_eval.evaluate(preds, gold)
    wrong = [{"id": i, "title": rows[i]["title"], "model": sorted(p), "yours": sorted(g)}
             for i, p, g in zip(ids, preds, gold) if p != g]
    return {"available": True, "model": models["topics"], "metrics": result, "missing": missing,
            "disagreements": wrong,
            "reference": _topics_dev_score()}


def _topics_dev_score() -> dict | None:
    """The topic model's own dev score on Lemotif pseudo-entries, from its model.json."""
    meta = (analysis.about() or {}).get("topics")
    if not meta:
        return None
    try:
        from writeitout_ml import inference
        raw = json.loads((inference.model_dir("topics") / "model.json").read_text(encoding="utf-8"))
    except Exception:
        return None
    score = raw.get("dev_entry_macro_f1")
    return {"macro_f1": score, "on": "Lemotif dev pseudo-entries"} if score is not None else None
