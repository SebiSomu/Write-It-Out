from datetime import datetime, timezone
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import db, vault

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
    sql, args = "SELECT * FROM entries", ()
    if status:
        sql, args = sql + " WHERE status = ?", (status,)
    with db.connect() as con:
        rows = con.execute(sql + " ORDER BY created_at DESC, id DESC", args).fetchall()
    return [
        EntrySummary(id=r["id"], title=r["title"], status=r["status"], created_at=r["created_at"],
                     updated_at=r["updated_at"], word_count=words(r["body"]), excerpt=excerpt(r["body"]))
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
    return {"app": "write-it-out", "exported_at": now(), "entries": [dict(r) for r in rows]}


@app.delete("/api/entries", status_code=204)
def delete_all(confirm: str = Query(..., description="Must be 'delete'")):
    if confirm != "delete":
        raise HTTPException(400, "Pass confirm=delete to delete every entry")
    with db.connect() as con:
        con.execute("DELETE FROM entries")
    return Response(status_code=204)
