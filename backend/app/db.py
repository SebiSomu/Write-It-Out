"""Encrypted SQLite (SQLCipher) storage for entries. Opening needs the vault key."""
from contextlib import contextmanager

import sqlcipher3

from . import vault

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


@contextmanager
def connect():
    key = vault.current_key()  # raises vault.Locked when nobody is logged in
    con = sqlcipher3.connect(vault.current_db_path())
    try:
        con.execute(vault.key_pragma(key))
        con.row_factory = sqlcipher3.Row
        yield con
        con.commit()
    finally:
        con.close()


def init() -> None:
    """Create or upgrade the schema. Called right after login or registration."""
    with connect() as con:
        con.executescript(SCHEMA)
        cols = {r["name"] for r in con.execute("PRAGMA table_info(entries)")}
        if "title" not in cols:  # journals created before titles existed
            con.execute("ALTER TABLE entries ADD COLUMN title TEXT NOT NULL DEFAULT ''")
