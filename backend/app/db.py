"""SQLite storage for entries.

Plain SQLite for now. Encryption (SQLCipher + Argon2id passphrase) replaces
`connect()` in the next step; the rest of the code does not change.
"""
import sqlite3
from contextlib import contextmanager
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "journal.sqlite3"

SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    title       TEXT    NOT NULL DEFAULT '',
    body        TEXT    NOT NULL DEFAULT '',
    status      TEXT    NOT NULL DEFAULT 'draft' CHECK (status IN ('draft', 'done')),
    created_at  TEXT    NOT NULL,
    updated_at  TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS entries_created ON entries (created_at);
"""


def init(path: Path | None = None) -> None:
    path = path or DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with connect(path) as con:
        con.executescript(SCHEMA)
        cols = {r["name"] for r in con.execute("PRAGMA table_info(entries)")}
        if "title" not in cols:  # databases created before titles existed
            con.execute("ALTER TABLE entries ADD COLUMN title TEXT NOT NULL DEFAULT ''")


@contextmanager
def connect(path: Path | None = None):
    con = sqlite3.connect(path or DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        yield con
        con.commit()
    finally:
        con.close()
